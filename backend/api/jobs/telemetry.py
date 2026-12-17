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


"""Spans for background-job lifecycle events (docs/architecture/6_observability.md).

One short span per state change, never per poll: ``job.submit``, ``job.queued``
(ends the wait, when the service starts the job), ``job.resumed``,
``job.collect`` (around storing the outputs) and ``job.finished``. Every span
carries ``job.id``, so a job's history is one Phoenix filter
(``job.id == '...'``) even though its events happen in different requests,
ticks and replicas.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Optional


def _tracer():
    from api.telemetry import active_tracer, get_ops_tracer, has_active_otel_span

    if has_active_otel_span():
        return active_tracer()
    return get_ops_tracer()


def _seconds_since(iso: Optional[str]) -> Optional[float]:
    if not iso:
        return None
    try:
        start = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return round((datetime.now(timezone.utc) - start).total_seconds(), 1)


def _base(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job.id": str(job.get("id") or ""),
        "job.type": job.get("job_type") or "",
        "job.tool": job.get("tool_name") or "",
        "session.id": job.get("session_id") or "",
        "job.upstream_id": job.get("upstream_job_id") or "",
    }


def _set(span, attributes: dict[str, Any]) -> None:
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(key, value)


@contextmanager
def job_span(name: str, job: dict[str, Any], **attributes: Any) -> Iterator[Any]:
    """A span for one lifecycle event of ``job``; the body's duration is the span's."""
    from contextlib import nullcontext

    from api.telemetry import has_active_otel_span, ops_trace_scope

    tracer = _tracer()
    scope_cm = nullcontext() if has_active_otel_span() else ops_trace_scope(tracer)
    with scope_cm:
        with tracer.start_as_current_span(name) as span:
            _set(span, {**_base(job), **attributes})
            yield span


def job_event(name: str, job: dict[str, Any], **attributes: Any) -> None:
    with job_span(name, job, **attributes):
        pass


def queued(job: dict[str, Any]) -> None:
    """The service has started the job: how long it waited, from submission."""
    job_event("job.queued", job, **{"job.queue_wait_s": _seconds_since(job.get("created_at"))})


def finished(job: dict[str, Any], status: str, progress: Optional[dict[str, Any]] = None,
             error: Optional[str] = None) -> None:
    """The job reached a final status: wall time, speed and where it ran."""
    progress = progress or job.get("progress") or {}
    warnings = [w.get("code") for w in progress.get("warnings") or [] if isinstance(w, dict)]
    job_event(
        "job.finished",
        job,
        **{
            "job.status": status,
            "job.wall_s": _seconds_since(job.get("created_at")),
            "job.ns_per_day": progress.get("ns_per_day"),
            "job.simulated_ps": progress.get("simulated_ps"),
            "job.platform": progress.get("platform"),
            "job.device": progress.get("device"),
            "job.warnings": ",".join(w for w in warnings if w) or None,
            "job.error": (error or "")[:500] or None,
        },
    )
