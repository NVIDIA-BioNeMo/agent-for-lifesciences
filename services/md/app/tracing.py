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


"""OpenTelemetry spans for md runs, sent to Phoenix over OTLP/HTTP.

On only when MD_OTLP_TRACES_ENDPOINT is set (e.g. http://phoenix:6006/v1/traces);
otherwise every call here is a no-op. One ``md.run`` span per run of a job,
with a child span per phase (``md.prepare``, ``md.minimize``, ``md.nvt_heat``,
..., ``md.production``) and one ``md.chunk`` per stored MDsm chunk. The run
span carries the job id the backend's ``job.*`` spans use, so the two sides
line up on one Phoenix filter.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

_tracer: Any = None
_configured = False


def tracer() -> Any:
    """The md tracer, or None when tracing is off (no endpoint, or no exporter)."""
    global _tracer, _configured
    if _configured:
        return _tracer
    _configured = True
    endpoint = os.environ.get("MD_OTLP_TRACES_ENDPOINT", "").strip()
    if not endpoint:
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:
        logger.warning("Tracing is off: the OpenTelemetry exporter is missing (%s)", exc)
        return None
    project_name = (
        os.environ.get("PHOENIX_OPS_PROJECT_NAME")
        or os.environ.get("PHOENIX_PROJECT_NAME")
        or "aevom-ops"
    )
    provider = TracerProvider(resource=Resource.create({
        "service.name": "aevom-md",
        # Phoenix files MD worker spans under the ops project, alongside
        # the backend's reconciler job.* spans and separate from chat traces.
        "openinference.project.name": project_name,
    }))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    _tracer = provider.get_tracer("aevom.md")
    logger.info("Tracing md runs to %s", endpoint)
    return _tracer


def _set(span: Any, attributes: dict[str, Any]) -> None:
    for key, value in attributes.items():
        if value is not None and value != "":
            span.set_attribute(key, value if isinstance(value, (bool, int, float, str)) else str(value))


class RunTrace:
    """The spans of one run of one job; every method is safe to call with tracing off."""

    def __init__(self, job_id: str, job_type: str, **attributes: Any):
        self._tracer = tracer()
        self._run = None
        self._phase = None
        self._phase_name: Optional[str] = None
        self._context = None
        if self._tracer is None:
            return
        from opentelemetry import trace

        self._run = self._tracer.start_span("md.run")
        _set(self._run, {"job.upstream_id": job_id, "job.type": job_type, **attributes})
        self._context = trace.set_span_in_context(self._run)

    def progress(self, progress: dict[str, Any]) -> None:
        """Open a phase span when the reported phase changes."""
        if self._run is None:
            return
        phase = progress.get("phase")
        if not phase or phase == self._phase_name:
            return
        self._end_phase()
        self._phase_name = phase
        self._phase = self._tracer.start_span(f"md.{phase}", context=self._context)

    def chunk(self, chunk: dict[str, Any]) -> None:
        if self._run is None:
            return
        span = self._tracer.start_span("md.chunk", context=self._context)
        _set(span, {f"chunk.{k}": v for k, v in chunk.items() if not isinstance(v, (dict, list))})
        span.end()

    def finish(self, status: str, error: Optional[str] = None, progress: Optional[dict[str, Any]] = None,
               result: Optional[dict[str, Any]] = None) -> None:
        if self._run is None:
            return
        self._end_phase()
        progress, result = progress or {}, result or {}
        _set(self._run, {
            "md.status": status,
            "md.error": (error or "")[:500],
            "md.ns_per_day": progress.get("ns_per_day"),
            "md.simulated_ps": progress.get("simulated_ps"),
            "md.platform": result.get("platform") or progress.get("platform"),
            "md.device": result.get("device") or progress.get("device"),
            "md.atoms": result.get("atoms"),
            "md.frames": result.get("frames"),
        })
        if status == "failed":
            from opentelemetry.trace import Status, StatusCode

            self._run.set_status(Status(StatusCode.ERROR, (error or "")[:200]))
        self._run.end()
        self._run = None

    def _end_phase(self) -> None:
        if self._phase is not None:
            self._phase.end()
            self._phase = None
