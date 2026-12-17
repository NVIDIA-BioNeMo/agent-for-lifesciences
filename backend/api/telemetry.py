# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Telemetry module for Aevom using OpenTelemetry and Arize Phoenix.

This module initializes OpenTelemetry tracing with Phoenix as the collector,
and provides helpers for creating spans throughout the application.
"""

import json
import logging
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry import metrics as otel_metrics
from opentelemetry.trace import Span, Status, StatusCode, Tracer

logger = logging.getLogger(__name__)

# Context variable to hold the current chat span for nested instrumentation
_current_chat_span: ContextVar[Optional[Span]] = ContextVar(
    "current_chat_span", default=None
)
_current_iteration_span: ContextVar[Optional[Span]] = ContextVar(
    "current_iteration_span", default=None
)
# Active tracer override for scoped ops/background work (e.g. post-turn
# compaction) so shared helpers like LLMClient.complete() emit child spans
# onto the same Phoenix project as their parent span.
_active_tracer: ContextVar[Optional[Tracer]] = ContextVar(
    "active_tracer", default=None
)

# When True, ToolRegistry.execute() skips span creation.
# Used by training to suppress real-time tool spans (reconstructed at verify time).
_skip_tool_spans: ContextVar[bool] = ContextVar("skip_tool_spans", default=False)

# Hex span_id (16-char lower-hex) of the most recently opened tool.{name} span
# in this task. Written by ``trace_tool_execution`` so the training resource
# server (training/nemo_gym_wrapper/app.py:execute_tool) can recover the live
# tool span_id after ToolRegistry.execute() returns and store it on the
# per-call ``session.tool_calls[i]`` record. EpisodeSpan.finalize_trace()
# then uses these IDs to target per-tool reward annotations at the actual
# ``tool.{name}`` spans instead of falling back to the root ``chat_request``.
# Lives in a ContextVar so concurrent FastAPI requests don't clobber each
# other's IDs.
_last_tool_span_id: ContextVar[Optional[str]] = ContextVar(
    "last_tool_span_id", default=None
)

# Chat/agent tracer and ops/background tracer (initialized lazily)
_tracer: Optional[Tracer] = None
_tracer_provider: Any = None
_ops_tracer: Optional[Tracer] = None
_ops_tracer_provider: Any = None
_initialized: bool = False

# Metrics
_meter: Optional[otel_metrics.Meter] = None
_token_counter: Optional[otel_metrics.Counter] = None


class TokenAccumulator:
    """Thread-safe token counter shared across graph nodes via ContextVar.

    Because the ContextVar holds a reference to a mutable object, LangGraph's
    per-node ContextVar copy still points to the *same* accumulator instance,
    so writes from inside graph nodes are visible outside.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.input_tokens = 0
        self.output_tokens = 0

    def add(self, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens


_token_accumulator: ContextVar[Optional[TokenAccumulator]] = ContextVar(
    "token_accumulator", default=None
)


def set_token_accumulator(acc: Optional[TokenAccumulator]) -> None:
    _token_accumulator.set(acc)


def get_token_accumulator() -> Optional[TokenAccumulator]:
    return _token_accumulator.get()


def init_telemetry() -> Tracer:
    """Initialize OpenTelemetry with Phoenix collector.

    Configures two dedicated TracerProviders via ``phoenix.otel.register``:
    - Chat/agent project (``PHOENIX_PROJECT_NAME``, default ``"aevom"``)
    - Ops/background project (``PHOENIX_OPS_PROJECT_NAME``, default ``"aevom-ops"``)

    Both providers use ``batch=True`` (non-blocking BatchSpanProcessor) and
    ``set_global_tracer_provider=False`` so third-party libraries with native
    OTel support (such as FastAPI >= 0.142) never export unsolicited spans
    into Phoenix.

    Returns:
        The configured chat/agent Tracer instance.
    """
    global _tracer, _tracer_provider, _ops_tracer, _ops_tracer_provider
    global _initialized, _meter, _token_counter

    if _initialized:
        return _tracer

    endpoint = os.environ.get("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:4317")

    try:
        from phoenix.otel import register

        project_name = os.environ.get("PHOENIX_PROJECT_NAME", "aevom")
        ops_project_name = os.environ.get("PHOENIX_OPS_PROJECT_NAME", "aevom-ops")

        logger.info(f"Initializing OpenTelemetry with Phoenix endpoint: {endpoint}")

        tracer_provider = register(
            project_name=project_name,
            endpoint=endpoint,
            batch=True,
            set_global_tracer_provider=False,
        )
        _tracer_provider = tracer_provider
        _tracer = trace.get_tracer(
            "aevom",
            tracer_provider=tracer_provider,
        )

        if ops_project_name == project_name:
            _ops_tracer_provider = tracer_provider
            _ops_tracer = _tracer
        else:
            ops_provider = register(
                project_name=ops_project_name,
                endpoint=endpoint,
                batch=True,
                set_global_tracer_provider=False,
            )
            _ops_tracer_provider = ops_provider
            _ops_tracer = trace.get_tracer(
                "aevom.ops",
                tracer_provider=ops_provider,
            )

        _initialized = True

        logger.info(
            "OpenTelemetry initialized successfully for projects: chat=%s, ops=%s",
            project_name,
            ops_project_name,
        )

    except ImportError as e:
        logger.warning(
            f"Failed to import phoenix.otel: {e}. "
            "Telemetry will be disabled. Install arize-phoenix-otel to enable."
        )
        _tracer = trace.NoOpTracer()
        _ops_tracer = trace.NoOpTracer()
        _initialized = True
    except Exception as e:
        logger.exception(f"Failed to initialize telemetry: {e}")
        _tracer = trace.NoOpTracer()
        _ops_tracer = trace.NoOpTracer()
        _initialized = True

    # Metrics — separate try/except so a metrics failure doesn't kill tracing.
    # Exported only to a collector that takes them (AEVOM_OTEL_METRICS_ENDPOINT):
    # Phoenix accepts traces only, and exporting there failed every minute with
    # UNIMPLEMENTED. Numbers that matter are span attributes instead.
    try:
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

        metrics_endpoint = os.environ.get("AEVOM_OTEL_METRICS_ENDPOINT", "").strip()
        readers = []
        if metrics_endpoint:
            from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
                OTLPMetricExporter,
            )

            readers.append(PeriodicExportingMetricReader(
                OTLPMetricExporter(endpoint=metrics_endpoint, insecure=True)
            ))
        meter_provider = MeterProvider(metric_readers=readers)
        otel_metrics.set_meter_provider(meter_provider)
        _meter = otel_metrics.get_meter("aevom")
        _token_counter = _meter.create_counter(
            name="llm_agent_tokens_total",
            description="Cumulative LLM tokens consumed",
            unit="tokens",
        )
    except Exception as e:
        logger.warning(f"Metrics init failed (counter will be no-op): {e}")
        _meter = otel_metrics.get_meter("aevom")  # no-op
        _token_counter = _meter.create_counter(
            name="llm_agent_tokens_total",
            description="Cumulative LLM tokens consumed",
            unit="tokens",
        )

    return _tracer


def get_tracer() -> Tracer:
    """Get the chat/agent tracer instance, initializing if needed.

    Returns:
        The Tracer instance for interactive chat/agent spans.
    """
    global _tracer
    if not _initialized or _tracer is None:
        init_telemetry()
    return _tracer if _tracer is not None else trace.NoOpTracer()


def get_ops_tracer() -> Tracer:
    """Get the ops/background tracer instance (``PHOENIX_OPS_PROJECT_NAME``).

    Returns:
        The Tracer instance for out-of-band infra, reconciler, and background spans.
    """
    if not _initialized:
        init_telemetry()
    return _ops_tracer if _ops_tracer is not None else trace.NoOpTracer()


def active_tracer() -> Tracer:
    """Return the tracer bound to the current execution scope.

    Inside ``ops_trace_scope()``, returns the ops tracer so shared helpers
    (such as ``LLMClient.complete()`` during post-turn compaction) keep child
    spans in the same Phoenix project as their parent. Outside an explicit
    scope, delegates to ``get_tracer()``.
    """
    scoped = _active_tracer.get()
    return scoped if scoped is not None else get_tracer()


@contextmanager
def ops_trace_scope(tracer: Optional[Tracer] = None) -> Iterator[Tracer]:
    """Bind ``active_tracer()`` to the ops tracer for the duration of a block."""
    chosen = tracer if tracer is not None else get_ops_tracer()
    token = _active_tracer.set(chosen)
    try:
        yield chosen
    finally:
        _active_tracer.reset(token)


def has_active_otel_span() -> bool:
    """Return True when OpenTelemetry's ambient context carries a valid span."""
    try:
        current = trace.get_current_span()
        if current is None:
            return False
        sc = current.get_span_context()
        return bool(sc is not None and sc.is_valid)
    except Exception:
        return False


def resolve_parent_context(parent_span: Optional[Any] = None) -> Optional[Any]:
    """Resolve the OTel ``context`` kwarg for starting a child span.

    Priority:
    1. Explicit ``parent_span`` (for callers crossing threads/tasks manually).
    2. Ambient OTel active span — returning ``None`` lets OTel parent directly
       under ``trace.get_current_span()`` (covering ``tool.*``, ``context.compaction``,
       workflow subgraphs, ``force_respond``, and W3C ``traceparent``).
    3. Legacy fallback to ``_current_iteration_span`` / ``_current_chat_span``
       for callers or tests that use mock spans without valid OTel SpanContexts.
    """
    if parent_span is not None:
        return trace.set_span_in_context(parent_span)
    if has_active_otel_span():
        return None
    fallback = get_current_iteration_span() or get_current_chat_span()
    return trace.set_span_in_context(fallback) if fallback is not None else None


def get_token_counter() -> Optional[otel_metrics.Counter]:
    """Get the global token counter for recording LLM token usage."""
    return _token_counter


def flush_spans(timeout_ms: int = 10000) -> bool:
    """Force-flush all pending spans to the collector across chat and ops providers.

    Must be called after ending spans and before annotating them via the
    Phoenix REST API, otherwise the spans may not exist in Phoenix yet
    (OTel's BatchSpanProcessor queues exports).

    Returns:
        True if every configured provider flushed cleanly, False otherwise.
    """
    providers = []
    for provider in (_tracer_provider, _ops_tracer_provider):
        if provider is not None and hasattr(provider, "force_flush") and provider not in providers:
            providers.append(provider)
    if not providers:
        return False
    ok = True
    for provider in providers:
        try:
            if not provider.force_flush(timeout_ms):
                ok = False
        except Exception:
            logger.exception("force_flush failed")
            ok = False
    return ok


def set_current_chat_span(span: Optional[Span]) -> None:
    """Set the current chat request span for context propagation."""
    _current_chat_span.set(span)


def get_current_chat_span() -> Optional[Span]:
    """Get the current chat request span."""
    return _current_chat_span.get()


def set_current_iteration_span(span: Optional[Span]) -> None:
    """Set the current reasoning iteration span for context propagation."""
    _current_iteration_span.set(span)


def get_current_iteration_span() -> Optional[Span]:
    """Get the current reasoning iteration span."""
    return _current_iteration_span.get()


def set_skip_tool_spans(skip: bool) -> None:
    """When True, ToolRegistry.execute() skips OTel span creation."""
    _skip_tool_spans.set(skip)


def should_skip_tool_spans() -> bool:
    """Check whether tool span creation should be suppressed."""
    return _skip_tool_spans.get()


def set_last_tool_span_id(span_id_hex: Optional[str]) -> None:
    """Record the most recently opened tool.{name} span_id (16-char hex)."""
    _last_tool_span_id.set(span_id_hex)


def get_last_tool_span_id() -> Optional[str]:
    """Read the most recently opened tool.{name} span_id (16-char hex).

    Returns ``None`` if no tool span has been opened in this contextvars
    context, or if the producing tracer is a no-op (no valid span_id).
    """
    return _last_tool_span_id.get()


# =====================================================================
# OpenInference semantic-convention helpers
# =====================================================================
#
# Phoenix's trace UI renders LLM messages, reasoning, tool calls, and
# trace-level I/O ONLY from OpenInference attributes (openinference.span.kind
# + the flattened llm.input_messages.* / llm.output_messages.* / input.value /
# output.value schema). Aevom historically stored everything in custom
# attributes (llm.raw.*, chat.*, judge.*, tool.*) on UNKNOWN-kind spans, which
# the upgraded arize-phoenix 13.x UI does not surface in its rendered panels.
#
# These helpers are PURELY ADDITIVE: callers keep emitting all existing custom
# + profiling attributes (every field scripts/profile_run.py reads) and ALSO
# call these to make the same data render natively. Every helper is
# try/except-guarded -- telemetry must never break the training loop.
#
# Reasoning note: the canonical OpenInference spec only defines
# ``message_content.type`` values "text"/"image", so we surface reasoning via
# the reliably-rendered ``message.content`` string (reasoning concatenated with
# any final assistant text) rather than a non-standard reasoning content block.


def _safe_set(span: Optional[Span], key: str, value: Any) -> None:
    if span is None or value is None:
        return
    try:
        span.set_attribute(key, value)
    except Exception:
        pass


def set_span_kind(span: Optional[Span], kind: str) -> None:
    """Set ``openinference.span.kind`` (ALL CAPS: LLM/AGENT/TOOL/CHAIN/EVALUATOR)."""
    _safe_set(span, "openinference.span.kind", kind)


def _to_value_mime(value: Any) -> tuple[str, str]:
    if isinstance(value, str):
        return value, "text/plain"
    try:
        return json.dumps(value, default=str), "application/json"
    except Exception:
        return str(value), "text/plain"


def set_io(
    span: Optional[Span],
    input_value: Any = None,
    output_value: Any = None,
) -> None:
    """Set OpenInference ``input.value`` / ``output.value`` (+ mime) on a span.

    The trace-list Input/Output columns are read from the ROOT span's
    ``input.value`` / ``output.value``; child spans use these for their own
    detail panels.
    """
    if span is None:
        return
    if input_value is not None:
        val, mime = _to_value_mime(input_value)
        _safe_set(span, "input.value", val)
        _safe_set(span, "input.mime_type", mime)
    if output_value is not None:
        val, mime = _to_value_mime(output_value)
        _safe_set(span, "output.value", val)
        _safe_set(span, "output.mime_type", mime)


def _normalize_message_content(content: Any) -> Optional[str]:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            else:
                parts.append(json.dumps(item, default=str))
        return "\n".join(parts)
    try:
        return json.dumps(content, default=str)
    except Exception:
        return str(content)


def _normalize_tool_call(tc: Any) -> Optional[tuple[Optional[str], str, str]]:
    if not isinstance(tc, dict):
        return None
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    tc_id = tc.get("id")
    name = tc.get("name") or fn.get("name") or ""
    raw_args = tc.get("arguments") if "arguments" in tc else fn.get("arguments", "")
    if raw_args is None:
        args_str = ""
    elif isinstance(raw_args, str):
        args_str = raw_args
    else:
        try:
            args_str = json.dumps(raw_args, default=str)
        except Exception:
            args_str = str(raw_args)
    return tc_id, str(name), args_str


def set_session_id(span: Optional[Span], session_id: Optional[str]) -> None:
    """Set OpenInference ``session.id`` so Phoenix groups multi-turn chats in Sessions."""
    if session_id:
        _safe_set(span, "session.id", str(session_id))


def set_llm_token_counts(
    span: Optional[Span],
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    *,
    total_tokens: Optional[int] = None,
    cache_read: Optional[int] = None,
    cache_write: Optional[int] = None,
    reasoning_tokens: Optional[int] = None,
) -> None:
    """Set OpenInference ``llm.token_count.*`` attributes on an LLM span."""
    if span is None:
        return
    if prompt_tokens is not None:
        _safe_set(span, "llm.token_count.prompt", int(prompt_tokens))
    if completion_tokens is not None:
        _safe_set(span, "llm.token_count.completion", int(completion_tokens))
    if total_tokens is not None:
        _safe_set(span, "llm.token_count.total", int(total_tokens))
    elif prompt_tokens is not None or completion_tokens is not None:
        _safe_set(
            span,
            "llm.token_count.total",
            int(prompt_tokens or 0) + int(completion_tokens or 0),
        )
    if cache_read:
        _safe_set(span, "llm.token_count.prompt_details.cache_read", int(cache_read))
    if cache_write:
        _safe_set(span, "llm.token_count.prompt_details.cache_write", int(cache_write))
    if reasoning_tokens:
        _safe_set(
            span,
            "llm.token_count.completion_details.reasoning",
            int(reasoning_tokens),
        )


def set_input_messages(span: Optional[Span], messages: Optional[list]) -> None:
    """Flatten a chat-history list onto ``llm.input_messages.{i}.message.*``.

    Accepts both OpenAI-style tool calls (``{id, function: {name, arguments}}``)
    and flat training-style tool calls (``{id, name, arguments}``).
    """
    if span is None or not messages:
        return
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        base = f"llm.input_messages.{i}.message"
        _safe_set(span, f"{base}.role", m.get("role") or "user")
        _safe_set(span, f"{base}.content", _normalize_message_content(m.get("content")))
        _safe_set(span, f"{base}.name", m.get("name"))
        _safe_set(span, f"{base}.tool_call_id", m.get("tool_call_id"))
        for k, tc in enumerate(m.get("tool_calls") or []):
            parsed = _normalize_tool_call(tc)
            if parsed is None:
                continue
            tc_id, name, args_str = parsed
            tb = f"{base}.tool_calls.{k}.tool_call"
            _safe_set(span, f"{tb}.id", tc_id)
            _safe_set(span, f"{tb}.function.name", name)
            _safe_set(span, f"{tb}.function.arguments", args_str)


def set_output_message(
    span: Optional[Span],
    *,
    role: str = "assistant",
    reasoning: Optional[str] = None,
    content: Optional[str] = None,
    tool_calls: Optional[list] = None,
) -> None:
    """Set the single assistant output message on ``llm.output_messages.0``.

    Reasoning and final content are concatenated into ``message.content`` (the
    field Phoenix renders most reliably) so per-turn chain-of-thought is always
    visible even on tool-calling turns that emit no final assistant text.
    Tool calls are flattened under ``message.tool_calls.{k}.tool_call.*``.
    """
    if span is None:
        return
    base = "llm.output_messages.0.message"
    _safe_set(span, f"{base}.role", role)
    parts = [p for p in (reasoning, content) if p]
    if parts:
        _safe_set(span, f"{base}.content", "\n\n".join(parts))
    for k, tc in enumerate(tool_calls or []):
        parsed = _normalize_tool_call(tc)
        if parsed is None:
            continue
        tc_id, name, args_str = parsed
        tb = f"{base}.tool_calls.{k}.tool_call"
        _safe_set(span, f"{tb}.id", tc_id)
        _safe_set(span, f"{tb}.function.name", name)
        _safe_set(span, f"{tb}.function.arguments", args_str)


def set_llm_tools(span: Optional[Span], tool_schemas: Optional[list]) -> None:
    """Flatten advertised tool schemas onto ``llm.tools.{k}.tool.json_schema``."""
    if span is None or not tool_schemas:
        return
    for k, schema in enumerate(tool_schemas):
        try:
            js = schema if isinstance(schema, str) else json.dumps(schema, default=str)
        except Exception:
            continue
        _safe_set(span, f"llm.tools.{k}.tool.json_schema", js)


def record_llm_request_openinference(
    span: Optional[Span],
    *,
    model_name: str,
    messages: Optional[list] = None,
    tools: Optional[list] = None,
) -> None:
    """Attach standard OpenInference LLM request attributes onto a span."""
    if span is None:
        return
    set_span_kind(span, "LLM")
    _safe_set(span, "llm.model_name", model_name)
    set_input_messages(span, messages)
    set_llm_tools(span, tools)
    if messages:
        # Surface the most recent non-system message in the Input column preview.
        preview = None
        for m in reversed(messages):
            if isinstance(m, dict) and m.get("role") != "system":
                preview = _normalize_message_content(m.get("content"))
                if preview:
                    break
        if preview is not None:
            set_io(span, input_value=preview)


def record_llm_response_openinference(
    span: Optional[Span],
    *,
    content: Optional[str] = None,
    reasoning: Optional[str] = None,
    tool_calls: Optional[list] = None,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    cache_read: Optional[int] = None,
    cache_write: Optional[int] = None,
    reasoning_tokens: Optional[int] = None,
) -> None:
    """Attach standard OpenInference LLM response + token attributes onto a span."""
    if span is None:
        return
    set_output_message(
        span,
        reasoning=reasoning,
        content=content,
        tool_calls=tool_calls,
    )
    set_llm_token_counts(
        span,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cache_read=cache_read,
        cache_write=cache_write,
        reasoning_tokens=reasoning_tokens,
    )
    output_preview: Any = None
    if content:
        output_preview = content
    elif tool_calls:
        names = [
            parsed[1]
            for tc in tool_calls
            if (parsed := _normalize_tool_call(tc)) is not None and parsed[1]
        ]
        output_preview = f"tool_calls: {', '.join(names)}" if names else tool_calls
    elif reasoning:
        output_preview = reasoning
    if output_preview is not None:
        set_io(span, output_value=output_preview)


def trace_tool_execution(tool_name: str, arguments: dict[str, Any]) -> Span:
    """Create a span for tool execution.

    Args:
        tool_name: Name of the tool being executed.
        arguments: Tool arguments (will be serialized as attributes).

    Returns:
        The started span.
    """
    tracer = active_tracer()
    context = resolve_parent_context()

    span = tracer.start_span(f"tool.{tool_name}", context=context)
    span.set_attribute("tool.name", tool_name)

    # OpenInference: render as a TOOL span with structured I/O in Phoenix.
    # Additive -- the tool.name / tool.arg.* attrs below are preserved.
    set_span_kind(span, "TOOL")
    set_io(span, input_value=arguments)
    _safe_set(span, "tool.parameters", _to_value_mime(arguments)[0])

    # Record the live span_id so the training resource server can recover it
    # after registry.execute() returns and target per-tool reward annotations
    # at this exact span (instead of falling back to the root chat_request).
    # No-op tracer / invalid context yields a zero span_id, which we treat
    # as "unknown" (None) to keep downstream lookups simple.
    try:
        sc = span.get_span_context()
        if sc is not None and sc.is_valid and sc.span_id != 0:
            set_last_tool_span_id(format(sc.span_id, "016x"))
        else:
            set_last_tool_span_id(None)
    except Exception:
        set_last_tool_span_id(None)

    # Add arguments as attributes (be careful with large values)
    for key, value in arguments.items():
        # Limit string values to prevent huge spans
        str_value = str(value)
        if len(str_value) > 500:
            str_value = str_value[:500] + "...[truncated]"
        span.set_attribute(f"tool.arg.{key}", str_value)

    return span


class ChatSpanContext:
    """Context manager for chat request spans.

    Creates a root ``chat_request`` span for the entire chat turn, attaches it
    to OpenTelemetry's ambient context so standard ``start_as_current_span()``
    calls nest underneath it automatically, and records both Aevom custom
    attributes and OpenInference semantic conventions (including ``session.id``).
    """

    def __init__(
        self,
        user_message: str,
        model_name: Optional[str] = None,
        session_id: Optional[str] = None,
    ):
        self.user_message = user_message or ""  # Full message, no truncation
        self.model_name = model_name
        self.session_id = session_id
        self.span: Optional[Span] = None
        self._token = None
        self._otel_token = None

    def __enter__(self) -> Span:
        tracer = get_tracer()
        # An empty context makes this the trace root even when a span is
        # already active (an HTTP server span, for one), so a user turn is
        # always a trace of its own.
        self.span = tracer.start_span("chat_request", context=otel_context.Context())
        self.span.set_attribute("chat.user_message", self.user_message)
        if self.session_id:
            self.span.set_attribute("chat.session_id", self.session_id)
        if self.model_name:
            self.span.set_attribute("llm.model", self.model_name)

        # OpenInference: render as an AGENT root trace grouped into Sessions.
        set_span_kind(self.span, "AGENT")
        set_io(self.span, input_value=self.user_message)
        set_session_id(self.span, self.session_id)
        _safe_set(self.span, "llm.model_name", self.model_name)

        # Attach to OTel ambient context AND legacy ContextVar so every
        # downstream span (standard OTel or legacy) inherits chat_request.
        try:
            self._otel_token = otel_context.attach(
                trace.set_span_in_context(self.span)
            )
        except Exception:
            self._otel_token = None
        self._token = _current_chat_span.set(self.span)
        return self.span

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.span:
            # GeneratorExit and CancelledError are normal cleanup, not errors
            import asyncio

            is_normal_exit = (
                exc_type is None
                or exc_type is GeneratorExit
                or (isinstance(exc_val, asyncio.CancelledError) if exc_val else False)
            )
            if is_normal_exit:
                current_status = getattr(self.span, "status", None)
                if getattr(current_status, "status_code", None) != StatusCode.ERROR:
                    self.span.set_status(Status(StatusCode.OK))
            else:
                self.span.set_status(Status(StatusCode.ERROR, str(exc_val)))
                self.span.record_exception(exc_val)
            self.span.end()

        if self._otel_token is not None:
            try:
                otel_context.detach(self._otel_token)
            except Exception:
                pass
            self._otel_token = None

        if self._token is not None:
            try:
                _current_chat_span.reset(self._token)
            except ValueError:
                _current_chat_span.set(None)
            self._token = None
        else:
            _current_chat_span.set(None)
        return False  # Don't suppress exceptions

    async def __aenter__(self) -> Span:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return self.__exit__(exc_type, exc_val, exc_tb)


class IterationSpanContext:
    """Context manager for reasoning iteration spans.

    Creates a child ``reasoning_iteration.N`` span (OpenInference kind ``CHAIN``)
    for each iteration of the tool-calling loop.

    When ``attach_otel=True`` (the default for synchronous/direct ``with`` usage),
    attaches the span to OpenTelemetry's ambient context for the block lifetime.
    ``TurnTraceScope`` passes ``attach_otel=False`` when opening an iteration
    that spans multiple LangGraph nodes, and activates it per node with
    ``trace.use_span(span, end_on_exit=False)`` so attach/detach always occur in
    the same coroutine context.
    """

    def __init__(
        self,
        iteration: int,
        *,
        parent_span: Optional[Span] = None,
        attach_otel: bool = True,
    ):
        self.iteration = iteration
        self._parent_span = parent_span
        self._attach_otel = attach_otel
        self.span: Optional[Span] = None
        self._token = None
        self._otel_token = None

    def __enter__(self) -> Span:
        tracer = active_tracer()

        parent = self._parent_span or get_current_chat_span()
        context = trace.set_span_in_context(parent) if parent is not None else None

        self.span = tracer.start_span(
            f"reasoning_iteration.{self.iteration}", context=context
        )
        self.span.set_attribute("iteration.number", self.iteration)
        set_span_kind(self.span, "CHAIN")

        if self._attach_otel:
            try:
                self._otel_token = otel_context.attach(
                    trace.set_span_in_context(self.span)
                )
            except Exception:
                self._otel_token = None
            self._token = _current_iteration_span.set(self.span)
        return self.span

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.span:
            # GeneratorExit and CancelledError are normal cleanup, not errors
            import asyncio

            is_normal_exit = (
                exc_type is None
                or exc_type is GeneratorExit
                or (isinstance(exc_val, asyncio.CancelledError) if exc_val else False)
            )
            if is_normal_exit:
                current_status = getattr(self.span, "status", None)
                if getattr(current_status, "status_code", None) != StatusCode.ERROR:
                    self.span.set_status(Status(StatusCode.OK))
            else:
                self.span.set_status(Status(StatusCode.ERROR, str(exc_val)))
                self.span.record_exception(exc_val)
            self.span.end()

        if self._otel_token is not None:
            try:
                otel_context.detach(self._otel_token)
            except Exception:
                pass
            self._otel_token = None

        if self._attach_otel:
            if self._token is not None:
                try:
                    _current_iteration_span.reset(self._token)
                except ValueError:
                    _current_iteration_span.set(None)
                self._token = None
            else:
                _current_iteration_span.set(None)
        return False

    async def __aenter__(self) -> Span:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return self.__exit__(exc_type, exc_val, exc_tb)


def add_span_event(name: str, attributes: Optional[dict[str, Any]] = None) -> None:
    """Add an event to the current active span (OTel ambient, iteration, or chat).

    Args:
        name: Event name.
        attributes: Optional event attributes.
    """
    span: Optional[Span] = None
    if has_active_otel_span():
        span = trace.get_current_span()
    if span is None:
        span = get_current_iteration_span() or get_current_chat_span()
    if span:
        span.add_event(name, attributes=attributes or {})


def get_current_span_id() -> Optional[str]:
    """Get the span_id of the current chat span as a hex string.

    This is used to pass the span_id to the frontend for feedback/annotation purposes.
    The span_id is formatted as a 16-character hex string (64-bit).

    Returns:
        The span_id as a hex string, or None if no chat span is active.
    """
    span = get_current_chat_span()
    if span is None:
        return None

    span_context = span.get_span_context()
    if span_context is None or not span_context.is_valid:
        return None

    # Format as 16-character hex string (64-bit span ID)
    return format(span_context.span_id, "016x")
