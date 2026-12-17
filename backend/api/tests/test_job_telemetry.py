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


"""Background jobs, the artifact store's limits and their telemetry.

A job's lifecycle is a handful of spans, one per state change, never one per
poll; the deployment-wide byte cap refuses with a message before the bundled
store's disk fills; and usage is reported by one replica per interval.
"""

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from api.db.models import JobStatus
from api.jobs import telemetry as job_telemetry
from api.jobs.manager import cancel_background_job
from api.jobs.reconciler import JobReconciler
from api.jobs.store import InMemoryJobStore
from api.storage import service as storage_service_module
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.service import DataStorageService, DeploymentQuotaExceededError
from api.storage.sweeper import report_capacity_once
from api.tests.test_background_jobs import (  # noqa: F401  (quiet is an autouse fixture)
    SESSION,
    FakeBackgroundTool,
    quiet,
    registry_of,
    scope_for,
    submitted,
)
from api.tools.base import JobPoll


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(job_telemetry, "_tracer", lambda: provider.get_tracer("test"))

    def finished(name=None):
        return [s for s in exporter.get_finished_spans() if name is None or s.name == name]

    return finished


@pytest.fixture
def storage_service():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


@pytest.mark.asyncio
class TestJobSpans:
    async def test_submission_is_a_span_carrying_the_job_id(self, spans):
        store = InMemoryJobStore()
        job_id = await submitted(store, FakeBackgroundTool())

        [span] = spans("job.submit")
        assert span.attributes["job.id"] == job_id
        assert span.attributes["job.type"] == "FAKE"
        assert span.attributes["session.id"] == SESSION
        assert span.attributes["job.upstream_id"] == "up-1"

    async def test_starting_is_one_span_with_the_queue_wait_however_often_it_is_polled(self, spans, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("queued"), JobPoll("running"), JobPoll("running"), JobPoll("running")])
        job_id = await submitted(store, tool)
        reconciler = JobReconciler(registry_of(tool), store, scope_for(storage_service))

        for _ in range(4):
            await reconciler.tick()

        [span] = spans("job.queued")
        assert span.attributes["job.id"] == job_id
        assert span.attributes["job.queue_wait_s"] >= 0
        assert {s.name for s in spans()} == {"job.submit", "job.queued"}

    async def test_completion_is_a_timed_collect_then_finished(self, spans, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("completed", progress={
            "fraction": 1.0, "ns_per_day": 1300.0, "platform": "CUDA", "device": "NVIDIA L40S"})])
        await submitted(store, tool)

        await JobReconciler(registry_of(tool), store, scope_for(storage_service)).tick()

        [collect] = spans("job.collect")
        assert collect.attributes["job.artifacts"] == 1
        [done] = spans("job.finished")
        assert done.attributes["job.status"] == "completed"
        assert (done.attributes["job.ns_per_day"], done.attributes["job.platform"]) == (1300.0, "CUDA")
        assert done.attributes["job.device"] == "NVIDIA L40S"
        assert done.attributes["job.wall_s"] >= 0

    async def test_a_failure_records_the_reason(self, spans, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("failed", error="NaN in coordinates")])
        await submitted(store, tool)

        await JobReconciler(registry_of(tool), store, scope_for(storage_service)).tick()

        [done] = spans("job.finished")
        assert done.attributes["job.status"] == "failed"
        assert "NaN" in done.attributes["job.error"]

    async def test_a_user_cancel_finishes_the_job_in_telemetry_too(self, spans):
        store, tool = InMemoryJobStore(), FakeBackgroundTool()
        job_id = await submitted(store, tool)

        await cancel_background_job(store.jobs[job_id], store, registry_of(tool))

        [done] = spans("job.finished")
        assert (done.attributes["job.id"], done.attributes["job.status"]) == (job_id, "cancelled")

    async def test_a_resume_names_the_reason_and_the_run_it_replaced(self, spans, storage_service):
        class Resumable(FakeBackgroundTool):
            resumable = True

            async def resume(self, job, storage):
                return await self.submit({})

        store = InMemoryJobStore()
        tool = Resumable([JobPoll("missing")])
        job_id = await submitted(store, tool)

        await JobReconciler(registry_of(tool), store, scope_for(storage_service)).tick()

        [span] = spans("job.resumed")
        assert span.attributes["job.id"] == job_id
        assert span.attributes["job.resumed_from"] == "up-1"
        assert span.attributes["job.upstream_id"] == "up-2"
        assert "restarted" in span.attributes["job.resume_reason"]
        assert store.jobs[job_id]["status"] == JobStatus.QUEUED_UPSTREAM.value


@pytest.mark.asyncio
class TestDeploymentCap:
    async def test_storing_past_the_deployment_cap_is_refused_with_a_reason(self, monkeypatch, storage_service):
        monkeypatch.setattr(storage_service_module, "DEPLOYMENT_QUOTA_BYTES", 10)
        await storage_service.store("pdb", b"ATOM12", metadata={"session_id": "a"})

        with pytest.raises(DeploymentQuotaExceededError) as excinfo:
            await storage_service.store("pdb", b"ATOM56", metadata={"session_id": "b"})
        assert "all sessions" in str(excinfo.value)

    async def test_remaining_room_is_the_tighter_of_the_two_limits(self, monkeypatch, storage_service):
        monkeypatch.setattr(storage_service_module, "DEPLOYMENT_QUOTA_BYTES", 100)
        monkeypatch.setattr(storage_service_module, "SESSION_QUOTA_BYTES", 1000)
        await storage_service.store("pdb", b"x" * 30, metadata={"session_id": "other"})

        assert await storage_service.remaining_quota("mine") == 70
        monkeypatch.setattr(storage_service_module, "DEPLOYMENT_QUOTA_BYTES", 0)
        assert await storage_service.remaining_quota("mine") == 1000
        monkeypatch.setattr(storage_service_module, "SESSION_QUOTA_BYTES", 0)
        assert await storage_service.remaining_quota("mine") is None


class _LockOnce:
    def __init__(self):
        self.taken = False

    async def set(self, key, value, nx=False, ex=None):
        if self.taken:
            return None
        self.taken = True
        return True


@pytest.mark.asyncio
class TestCapacityReport:
    async def test_one_replica_reports_usage_against_the_cap(self, monkeypatch):
        monkeypatch.setattr(storage_service_module, "DEPLOYMENT_QUOTA_BYTES", 1000)
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        lock = _LockOnce()

        async def usage():
            return 850, 3

        first = await report_capacity_once(redis=lock, tracer=provider.get_tracer("t"), usage=usage)
        second = await report_capacity_once(redis=lock, tracer=provider.get_tracer("t"), usage=usage)

        assert second is None
        [span] = exporter.get_finished_spans()
        assert span.name == "blob.capacity"
        assert dict(span.attributes) == first == {
            "blob.bytes": 850, "blob.sessions": 3, "blob.cap_bytes": 1000, "blob.used_fraction": 0.85}


def test_metrics_are_not_exported_to_phoenix_unless_a_collector_is_named(monkeypatch):
    import sys
    import types

    import opentelemetry.sdk.metrics.export as export

    from api import telemetry

    readers = []
    monkeypatch.setattr(export, "PeriodicExportingMetricReader", lambda *a, **k: readers.append(a) or None)
    monkeypatch.setitem(sys.modules, "phoenix.otel", types.SimpleNamespace(register=lambda **k: TracerProvider()))
    monkeypatch.delenv("AEVOM_OTEL_METRICS_ENDPOINT", raising=False)
    for name in ("_tracer", "_tracer_provider", "_meter", "_token_counter"):
        monkeypatch.setattr(telemetry, name, getattr(telemetry, name))
    monkeypatch.setattr(telemetry, "_initialized", False)

    telemetry.init_telemetry()

    assert readers == []
