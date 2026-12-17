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

"""Lightweight per-request telemetry scoping for the LangGraph agent.

LangGraph copies ``contextvars.Context`` per node execution, so ContextVar
mutations inside ``agent_node`` do not propagate into ``tool_node``. Rather
than keeping a module-level dict keyed by ``request_id`` (which can leak on
cancellations and bypasses OpenTelemetry's ambient context), ``stream_graph()``
creates one ``TurnTraceScope`` per chat turn and passes it through
``RunnableConfig["configurable"]["trace_scope"]``.

Each LangGraph node activates the active span via ``trace.use_span(span,
end_on_exit=False)`` for the duration of that node's execution so attach and
detach always occur in the same coroutine frame, and every downstream call
(LLM clients, tools, inline compaction, workflow subgraphs, HTTP spans,
sandbox claims, job submissions) inherits the parent via standard OpenTelemetry
context propagation.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Iterator, Optional

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from api.telemetry import (
    IterationSpanContext,
    _current_chat_span,
    _current_iteration_span,
    active_tracer,
    get_current_chat_span,
    set_session_id,
    set_span_kind,
)

_current_trace_scope: ContextVar[Optional["TurnTraceScope"]] = ContextVar(
    "current_trace_scope", default=None
)


class TurnTraceScope:
    """Mutable per-turn trace holder carried in ``RunnableConfig["configurable"]``."""

    def __init__(
        self,
        chat_span: Optional[Span],
        *,
        session_id: Optional[str] = None,
    ) -> None:
        self.chat_span = chat_span
        self.session_id = session_id
        self._active_iter_ctx: Optional[IterationSpanContext] = None
        self.iteration_count: int = 0
        self._scope_token: Optional[Token] = None

    def __enter__(self) -> "TurnTraceScope":
        self._scope_token = set_current_trace_scope(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        try:
            self.close_iteration()
        finally:
            if self._scope_token is not None:
                reset_current_trace_scope(self._scope_token)
                self._scope_token = None
        return False

    async def __aenter__(self) -> "TurnTraceScope":
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        return self.__exit__(exc_type, exc_val, exc_tb)

    @property
    def current_iteration_span(self) -> Optional[Span]:
        return self._active_iter_ctx.span if self._active_iter_ctx else None

    def start_iteration(self) -> Optional[Span]:
        """Close the previous iteration span (if open) and start the next one."""
        self.close_iteration()
        self.iteration_count += 1
        ctx = IterationSpanContext(
            self.iteration_count,
            parent_span=self.chat_span,
            attach_otel=False,
        )
        ctx.__enter__()
        if self.session_id and ctx.span is not None:
            set_session_id(ctx.span, self.session_id)
        self._active_iter_ctx = ctx
        return ctx.span

    def close_iteration(self, *, exit_reason: Optional[str] = None) -> None:
        """Close the active iteration span if one is open."""
        ctx = self._active_iter_ctx
        self._active_iter_ctx = None
        if ctx is None:
            return
        if exit_reason and ctx.span is not None:
            try:
                ctx.span.set_attribute("iteration.exit_reason", exit_reason)
            except Exception:
                pass
        ctx.__exit__(None, None, None)

    @contextmanager
    def use_iteration(self) -> Iterator[Optional[Span]]:
        """Activate the current iteration span in OTel ambient context for a node."""
        iter_span = self.current_iteration_span
        target = iter_span if iter_span is not None else self.chat_span
        if target is None:
            yield None
            return

        chat_tok = (
            _current_chat_span.set(self.chat_span)
            if self.chat_span is not None
            else None
        )
        iter_tok = (
            _current_iteration_span.set(iter_span)
            if iter_span is not None
            else None
        )
        try:
            with trace.use_span(target, end_on_exit=False):
                yield target
        finally:
            if iter_tok is not None:
                _current_iteration_span.reset(iter_tok)
            if chat_tok is not None:
                _current_chat_span.reset(chat_tok)

    @contextmanager
    def use_chat(self) -> Iterator[Optional[Span]]:
        """Activate ``chat_request`` directly in OTel ambient context."""
        if self.chat_span is None:
            yield None
            return

        chat_tok = _current_chat_span.set(self.chat_span)
        iter_tok = _current_iteration_span.set(None)
        try:
            with trace.use_span(self.chat_span, end_on_exit=False):
                yield self.chat_span
        finally:
            _current_iteration_span.reset(iter_tok)
            _current_chat_span.reset(chat_tok)


def set_current_trace_scope(scope: Optional[TurnTraceScope]) -> Token:
    return _current_trace_scope.set(scope)


def reset_current_trace_scope(token: Token) -> None:
    try:
        _current_trace_scope.reset(token)
    except ValueError:
        _current_trace_scope.set(None)


def get_trace_scope(config: Optional[dict[str, Any]] = None) -> Optional[TurnTraceScope]:
    """Read the active ``TurnTraceScope`` from ``RunnableConfig`` or ContextVar."""
    if isinstance(config, dict):
        configurable = config.get("configurable")
        if isinstance(configurable, dict):
            scope = configurable.get("trace_scope")
            if isinstance(scope, TurnTraceScope):
                return scope
    return _current_trace_scope.get()


@contextmanager
def use_node_iteration(
    config: Optional[dict[str, Any]] = None,
    *,
    rotate: bool = False,
) -> Iterator[Optional[Span]]:
    """Activate the iteration span for a LangGraph node body.

    - When running inside ``stream_graph()`` (``TurnTraceScope`` present):
      rotates to the next ``reasoning_iteration.N`` on ``agent_node`` and
      re-activates the active iteration in OTel ambient context on ``tool_node``.
    - When invoked directly via ``graph.ainvoke()`` without ``stream_graph()``
      (e.g. unit tests): stays completely stateless (no global dict).
    """
    scope = get_trace_scope(config)
    if scope is not None:
        if rotate:
            scope.start_iteration()
        with scope.use_iteration() as span:
            yield span
        return

    # Fallback for direct graph.ainvoke() wrapped in ChatSpanContext without
    # a TurnTraceScope: open a transient iteration span on rotate so callers
    # still get clean nesting with zero leaked global state.
    if rotate and get_current_chat_span() is not None:
        with IterationSpanContext(1) as span:
            yield span
        return

    yield None


@contextmanager
def use_node_force_respond(
    config: Optional[dict[str, Any]] = None,
) -> Iterator[Optional[Span]]:
    """Close the final iteration and open a ``force_respond`` span under ``chat_request``."""
    scope = get_trace_scope(config)
    if scope is not None:
        scope.close_iteration(exit_reason="limit")
        with scope.use_chat():
            with active_tracer().start_as_current_span("force_respond") as span:
                set_span_kind(span, "CHAIN")
                set_session_id(span, scope.session_id)
                try:
                    yield span
                except Exception as exc:
                    span.set_status(Status(StatusCode.ERROR, str(exc)[:500]))
                    raise
                else:
                    current_status = getattr(span, "status", None)
                    if getattr(current_status, "status_code", None) != StatusCode.ERROR:
                        span.set_status(Status(StatusCode.OK))
        return

    yield None
