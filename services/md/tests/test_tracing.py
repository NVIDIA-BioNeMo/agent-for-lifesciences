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


"""md run spans: off without an endpoint, and shaped run > phase / chunk when on."""

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import tracing


@pytest.fixture
def exporter(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_tracer", provider.get_tracer("test"))
    monkeypatch.setattr(tracing, "_configured", True)
    return exporter


def test_without_an_endpoint_tracing_is_off(monkeypatch):
    monkeypatch.delenv("MD_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.setattr(tracing, "_tracer", None)
    monkeypatch.setattr(tracing, "_configured", False)

    assert tracing.tracer() is None
    trace = tracing.RunTrace("job1", "MDeq")
    trace.progress({"phase": "prepare"})
    trace.chunk({"index": 0})
    trace.finish("completed")  # no spans, no errors


def test_a_run_has_one_span_per_phase_and_chunk_under_it(exporter):
    trace = tracing.RunTrace("job1", "MDsm", **{"md.seed": 7})
    for phase in ("prepare", "prepare", "minimize", "production", "production"):
        trace.progress({"phase": phase, "fraction": 0.1})
    trace.chunk({"index": 0, "name": "chunk_000", "end_time_ps": 10000.0, "frames": [1, 2]})
    trace.finish("completed", progress={"ns_per_day": 1290.5},
                 result={"platform": "CUDA", "device": "NVIDIA L40S", "atoms": 24629, "frames": 1000})

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert sorted(spans) == ["md.chunk", "md.minimize", "md.prepare", "md.production", "md.run"]
    run = spans["md.run"]
    for name in ("md.chunk", "md.minimize", "md.prepare", "md.production"):
        assert spans[name].parent.span_id == run.context.span_id
    assert run.attributes["job.upstream_id"] == "job1"
    assert run.attributes["md.seed"] == 7
    assert (run.attributes["md.platform"], run.attributes["md.ns_per_day"]) == ("CUDA", 1290.5)
    assert run.attributes["md.atoms"] == 24629
    assert spans["md.chunk"].attributes["chunk.end_time_ps"] == 10000.0
    assert "chunk.frames" not in spans["md.chunk"].attributes


def test_a_failed_run_is_an_error(exporter):
    trace = tracing.RunTrace("job2", "MDeq")
    trace.progress({"phase": "nvt_heat"})
    trace.finish("failed", "NaN in positions")

    run = next(s for s in exporter.get_finished_spans() if s.name == "md.run")
    assert run.status.status_code.name == "ERROR"
    assert run.attributes["md.error"] == "NaN in positions"
