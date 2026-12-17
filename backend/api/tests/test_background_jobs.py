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

"""Background jobs: submit returns at once, the reconciler drives the rest.

What matters is the contract each side keeps: the tool call never waits for
the work, the job row exists (committed) before the model hears about it, and
a finished job's outputs are stored exactly once, in the session that asked.
"""

import asyncio
import sys
import types
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import pytest

from api.jobs import manager as job_manager
from api.jobs.manager import JobManager, cancel_background_job
from api.jobs.reconciler import MAX_POLL_FAILURES, JobReconciler
from api.db.models import JobStatus
from api.jobs.store import InMemoryJobStore
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService
from api.tools import budget
from api.tools.base import (
    INVALID_ARGUMENTS,
    BackgroundSubmitError,
    BackgroundTool,
    ContentType,
    JobPoll,
    SubmittedJob,
)
from api.tools.registry import ToolRegistry

SESSION = "sess_md"
OTHER = "sess_other"


class FakeBackgroundTool(BackgroundTool):
    """A background tool whose service is a script of poll results."""

    def __init__(self, polls=(), submit_error=None):
        self.polls = list(polls)
        self.submit_error = submit_error
        self.submitted = []
        self.collected = []
        self.cancelled = []

    @property
    def name(self):
        return "fake_job"

    @property
    def job_type(self):
        return "FAKE"

    @property
    def service_url(self):
        return "http://fake:8000"

    def get_schema(self):
        return {"type": "function", "function": {"name": self.name, "description": "", "parameters": {}}}

    async def submit(self, arguments):
        if self.submit_error:
            raise self.submit_error
        self.submitted.append(arguments)
        return SubmittedJob(upstream_id=f"up-{len(self.submitted)}", message="Started.", progress={"phase": "queued"})

    async def cancel(self, upstream_id):
        self.cancelled.append(upstream_id)

    async def poll(self, upstream_id):
        item = self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]
        if isinstance(item, Exception):
            raise item
        return item

    async def collect(self, job, storage, poll):
        self.collected.append(job["id"])
        ref = await storage.store("pdb", b"ATOM", description="output")
        return {"artifact_refs": [ref], "topology_ref": ref}


class FakeRedis:
    def __await__(self):
        async def _self():
            return self

        return _self().__await__()

    async def get(self, key):
        return None

    async def set(self, key, value, ex=None):
        pass

    async def delete(self, key):
        pass


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    from api.telemetry import set_skip_tool_spans

    module = types.ModuleType("api.redis")
    module.get_redis = lambda: FakeRedis()
    monkeypatch.setitem(sys.modules, "api.redis", module)
    original = budget.active_budgets()
    set_skip_tool_spans(True)
    yield
    set_skip_tool_spans(False)
    budget.set_budgets(original)


@pytest.fixture
def storage_service():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


def scope_for(service):
    @asynccontextmanager
    async def scope(session_id):
        yield SessionScopedStorage(service, session_id)

    return scope


@pytest.mark.asyncio
class TestSubmission:
    async def test_submit_returns_at_once_with_a_recorded_job(self):
        store, tool = InMemoryJobStore(), FakeBackgroundTool()
        manager = JobManager(session=None, background_store=store)

        result, job_id, status = await manager.submit_background(tool, {"x": 1}, session_id=SESSION)

        assert result.content_type == ContentType.TEXT
        assert job_id in result.data and "job_status" in result.data
        assert status == "queued_upstream"
        row = store.jobs[job_id]
        assert (row["session_id"], row["job_type"], row["upstream_job_id"]) == (SESSION, "FAKE", "up-1")

    async def test_the_same_request_twice_returns_the_running_job_instead_of_a_second(self):
        store, tool = InMemoryJobStore(), FakeBackgroundTool()
        manager = JobManager(session=None, background_store=store)

        _, first, _ = await manager.submit_background(tool, {"x": 1}, session_id=SESSION)
        again, second, _ = await manager.submit_background(tool, {"x": 1}, session_id=SESSION)
        _, other, _ = await manager.submit_background(tool, {"x": 1}, session_id=OTHER)

        assert second == first and "already running" in again.data
        assert other != first
        assert len(tool.submitted) == 2

    async def test_a_finished_job_does_not_block_rerunning_it(self):
        store, tool = InMemoryJobStore(), FakeBackgroundTool()
        manager = JobManager(session=None, background_store=store)
        _, first, _ = await manager.submit_background(tool, {"x": 1}, session_id=SESSION)
        await store.update(first, status=JobStatus.COMPLETED)

        _, second, _ = await manager.submit_background(tool, {"x": 1}, session_id=SESSION)

        assert second != first

    async def test_a_session_may_run_only_so_many_jobs_at_once(self, monkeypatch):
        monkeypatch.setattr(job_manager, "MAX_ACTIVE_JOBS_PER_SESSION", 2)
        store, tool = InMemoryJobStore(), FakeBackgroundTool()
        manager = JobManager(session=None, background_store=store)
        for x in (1, 2):
            await manager.submit_background(tool, {"x": x}, session_id=SESSION)

        refused, job_id, _ = await manager.submit_background(tool, {"x": 3}, session_id=SESSION)
        _, elsewhere, _ = await manager.submit_background(tool, {"x": 3}, session_id=OTHER)

        assert job_id is None and refused.content_type == ContentType.ERROR and "job_cancel" in refused.data
        assert elsewhere is not None
        assert len(tool.submitted) == 3

    async def test_a_refused_submission_records_nothing_and_refunds(self):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool(submit_error=BackgroundSubmitError("bad ref", invalid_arguments=True))

        result, job_id, _ = await JobManager(None, background_store=store).submit_background(tool, {})

        assert result.content_type == ContentType.ERROR and "bad ref" in result.data
        assert result.metadata.get(INVALID_ARGUMENTS) is True
        assert job_id is None and store.jobs == {}

    async def test_the_registry_routes_background_tools_to_the_job_manager(self):
        store, tool = InMemoryJobStore(), FakeBackgroundTool()
        registry = ToolRegistry()
        registry.register(tool)

        result = await registry.execute(
            "fake_job", {"x": 1}, session_id=SESSION, job_manager=JobManager(None, background_store=store)
        )

        assert tool.submitted == [{"x": 1}]
        assert result.job_id in store.jobs

    async def test_without_a_job_manager_the_tool_explains_instead_of_running(self):
        tool = FakeBackgroundTool()
        registry = ToolRegistry()
        registry.register(tool)

        result = await registry.execute("fake_job", {}, session_id=SESSION)

        assert result.content_type == ContentType.ERROR
        assert "background job" in result.data
        assert tool.submitted == []


async def submitted(store, tool, session_id=SESSION):
    _, job_id, _ = await JobManager(None, background_store=store).submit_background(tool, {}, session_id=session_id)
    return job_id


def registry_of(tool):
    return {tool.name: tool}


@pytest.mark.asyncio
class TestReconciler:
    async def test_progress_is_recorded_while_running(self, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("running", progress={"fraction": 0.4}, warnings=[{"code": "cpu_fallback"}])])
        job_id = await submitted(store, tool)

        await JobReconciler(registry_of(tool), store, scope_for(storage_service)).tick()

        row = store.jobs[job_id]
        assert row["status"] == "running"
        assert row["progress"]["fraction"] == 0.4
        assert row["progress"]["warnings"] == [{"code": "cpu_fallback"}]

    async def test_a_completed_job_is_collected_once_into_its_own_session(self, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("completed", progress={"fraction": 1.0})])
        job_id = await submitted(store, tool)
        reconciler = JobReconciler(registry_of(tool), store, scope_for(storage_service))

        await reconciler.tick()
        await reconciler.tick()

        row = store.jobs[job_id]
        assert row["status"] == "completed"
        assert tool.collected == [job_id]
        [ref] = row["result"]["artifact_refs"]
        assert await SessionScopedStorage(storage_service, SESSION).retrieve(ref) == b"ATOM"
        with pytest.raises(Exception):
            await SessionScopedStorage(storage_service, OTHER).retrieve(ref)

    async def test_a_job_the_service_forgot_is_failed_with_a_reason(self, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("missing")])
        job_id = await submitted(store, tool)

        await JobReconciler(registry_of(tool), store, scope_for(storage_service)).tick()

        assert store.jobs[job_id]["status"] == "failed"
        assert "restarted" in store.jobs[job_id]["error"]

    async def test_a_failed_job_keeps_the_services_reason(self, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("failed", error="trajectory too large")])
        job_id = await submitted(store, tool)

        await JobReconciler(registry_of(tool), store, scope_for(storage_service)).tick()

        assert store.jobs[job_id]["error"] == "trajectory too large"

    async def test_an_unreachable_service_is_retried_then_given_up_on(self, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([ConnectionError("refused")])
        job_id = await submitted(store, tool)
        reconciler = JobReconciler(registry_of(tool), store, scope_for(storage_service))

        for _ in range(MAX_POLL_FAILURES - 1):
            await reconciler.tick()
        assert store.jobs[job_id]["status"] == "queued_upstream"
        await reconciler.tick()
        assert store.jobs[job_id]["status"] == "failed"
        assert "Lost contact" in store.jobs[job_id]["error"]

    async def test_a_job_whose_tool_is_gone_is_failed(self, storage_service):
        store = InMemoryJobStore()
        job_id = await submitted(store, FakeBackgroundTool())

        await JobReconciler({}, store, scope_for(storage_service)).tick()

        assert store.jobs[job_id]["status"] == "failed"

    async def test_a_collect_failure_fails_the_job_instead_of_retrying_forever(self, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("completed")])

        async def broken(job, storage, poll):
            raise RuntimeError("disk full")

        tool.collect = broken
        job_id = await submitted(store, tool)

        await JobReconciler(registry_of(tool), store, scope_for(storage_service)).tick()

        assert store.jobs[job_id]["status"] == "failed"
        assert "disk full" in store.jobs[job_id]["error"]


    async def test_the_service_reporting_cancelled_marks_the_job_cancelled(self, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("cancelled", error="Cancelled while running.")])
        job_id = await submitted(store, tool)

        await JobReconciler(registry_of(tool), store, scope_for(storage_service)).tick()

        assert store.jobs[job_id]["status"] == "cancelled"
        assert tool.collected == []


@pytest.mark.asyncio
class TestSeveralReconcilers:
    """Each API replica runs a reconciler; a lease keeps them off each other's jobs."""

    async def test_two_reconcilers_collect_a_finished_job_once(self, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("completed", progress={"fraction": 1.0})])
        job_id = await submitted(store, tool)
        replicas = [JobReconciler(registry_of(tool), store, scope_for(storage_service)) for _ in range(2)]

        await asyncio.gather(*(replica.tick() for replica in replicas))
        await asyncio.gather(*(replica.tick() for replica in replicas))

        assert replicas[0].owner != replicas[1].owner
        assert tool.collected == [job_id]
        assert store.jobs[job_id]["status"] == "completed"

    async def test_a_job_held_by_another_replica_is_left_alone_until_its_lease_runs_out(self, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("running", progress={"fraction": 0.5})])
        job_id = await submitted(store, tool)
        assert await store.claim(job_id, "replica-that-died", 30)
        survivor = JobReconciler(registry_of(tool), store, scope_for(storage_service))

        await survivor.tick()
        assert store.jobs[job_id]["progress"].get("fraction") is None

        store.jobs[job_id]["claimed_until"] = datetime.now(timezone.utc) - timedelta(seconds=1)
        await survivor.tick()
        assert store.jobs[job_id]["progress"]["fraction"] == 0.5
        assert store.jobs[job_id]["claimed_by"] == survivor.owner

    async def test_a_replica_that_stops_cleanly_hands_its_jobs_over_at_once(self, storage_service):
        store = InMemoryJobStore()
        tool = FakeBackgroundTool([JobPoll("running", progress={"fraction": 0.5})])
        job_id = await submitted(store, tool)
        leaving = JobReconciler(registry_of(tool), store, scope_for(storage_service))
        await leaving.tick()

        await leaving.stop()
        successor = JobReconciler(registry_of(tool), store, scope_for(storage_service))
        await successor.tick()

        assert store.jobs[job_id]["claimed_by"] == successor.owner


@pytest.mark.asyncio
class TestCancel:
    async def test_cancelling_asks_the_service_and_marks_the_job(self):
        store, tool = InMemoryJobStore(), FakeBackgroundTool()
        job_id = await submitted(store, tool)

        job = await cancel_background_job(store.jobs[job_id], store, registry_of(tool))

        assert job["status"] == "cancelled" and "user" in job["error"]
        assert tool.cancelled == ["up-1"]
        assert await store.count_active(SESSION) == 0

    async def test_a_finished_job_is_not_cancelled(self):
        store, tool = InMemoryJobStore(), FakeBackgroundTool()
        job_id = await submitted(store, tool)
        await store.update(job_id, status=JobStatus.COMPLETED)

        job = await cancel_background_job(store.jobs[job_id], store, registry_of(tool))

        assert job["status"] == "completed" and tool.cancelled == []

    async def test_a_service_that_cannot_be_reached_still_leaves_the_job_cancelled(self):
        store, tool = InMemoryJobStore(), FakeBackgroundTool()

        async def unreachable(upstream_id):
            raise ConnectionError("refused")

        tool.cancel = unreachable
        job_id = await submitted(store, tool)

        assert (await cancel_background_job(store.jobs[job_id], store, registry_of(tool)))["status"] == "cancelled"


@pytest.mark.asyncio
class TestCompletionNotes:
    async def test_a_finished_job_is_announced_once(self):
        from api.graph.state import take_job_notices

        store, tool = InMemoryJobStore(), FakeBackgroundTool()
        done = await submitted(store, tool)
        _, running, _ = await JobManager(None, background_store=store).submit_background(
            tool, {"x": 2}, session_id=SESSION
        )
        theirs = await submitted(store, tool, session_id=OTHER)
        await store.update(done, status=JobStatus.COMPLETED, result={"trajectory_ref": "dcd_1"})
        await store.update(theirs, status=JobStatus.FAILED, error="x")

        first = await take_job_notices(store, SESSION)
        second = await take_job_notices(store, SESSION)

        assert [(n["id"], n["status"], n["trajectory_ref"]) for n in first] == [(done, "completed", "dcd_1")]
        assert second == []
        assert store.jobs[running]["notified_at"] is None
        assert store.jobs[theirs]["notified_at"] is None


class ChainedTool(FakeBackgroundTool):
    """A background tool that can wait for another job, store parts while running, and resume."""

    def __init__(self, polls=(), waits_for=None, can_resume=True):
        super().__init__(polls)
        self.waits_for = waits_for
        self.can_resume = can_resume
        self.partials = []
        self.resumed = []
        self.resume_error = None

    @property
    def name(self):
        return "chained_job"

    async def dependency(self, arguments, session_id):
        return self.waits_for

    async def collect_partial(self, job, storage, poll):
        new = [c for c in poll.progress.get("chunks", []) if c not in (job.get("result") or {}).get("stored", [])]
        if not new:
            return None
        self.partials.append(new)
        return {"stored": [*((job.get("result") or {}).get("stored") or []), *new]}

    @property
    def resumable(self):
        return self.can_resume

    async def resume(self, job, storage):
        if self.resume_error:
            raise self.resume_error
        self.resumed.append(job["upstream_job_id"])
        return SubmittedJob(upstream_id=f"up-resumed-{len(self.resumed)}", message="from chunk 1",
                            progress={"phase": "queued"})


@pytest.mark.asyncio
class TestDependentJobs:
    async def test_a_job_waits_then_starts_when_its_dependency_completes(self, storage_service):
        store = InMemoryJobStore()
        upstream = FakeBackgroundTool([JobPoll("running")])
        first = await submitted(store, upstream)
        tool = ChainedTool([JobPoll("running")], waits_for=first)
        result, job_id, status = await JobManager(None, background_store=store).submit_background(
            tool, {"x": 1}, session_id=SESSION)

        assert status == "pending" and "starts by itself" in result.data
        assert store.jobs[job_id]["upstream_job_id"] is None and tool.submitted == []
        assert await store.count_active(SESSION) == 2
        reconciler = JobReconciler({**registry_of(tool), **registry_of(upstream)}, store, scope_for(storage_service))
        await reconciler.tick()
        assert store.jobs[job_id]["status"] == "pending"

        await store.update(first, status=JobStatus.COMPLETED)
        await reconciler.tick()
        assert store.jobs[job_id]["upstream_job_id"] == "up-1" and tool.submitted == [{"x": 1}]
        assert store.jobs[job_id]["status"] in ("queued_upstream", "running")

    async def test_a_job_whose_dependency_fails_fails_with_the_reason(self, storage_service):
        store = InMemoryJobStore()
        first = await submitted(store, FakeBackgroundTool())
        tool = ChainedTool(waits_for=first)
        _, job_id, _ = await JobManager(None, background_store=store).submit_background(tool, {}, session_id=SESSION)
        await store.update(first, status=JobStatus.FAILED, error="NaN at step 40")

        await JobReconciler(registry_of(tool), store, scope_for(storage_service)).tick()

        assert store.jobs[job_id]["status"] == "failed" and "NaN at step 40" in store.jobs[job_id]["error"]
        assert tool.submitted == []

    async def test_a_waiting_job_can_be_cancelled(self):
        store = InMemoryJobStore()
        first = await submitted(store, FakeBackgroundTool())
        tool = ChainedTool(waits_for=first)
        _, job_id, _ = await JobManager(None, background_store=store).submit_background(tool, {}, session_id=SESSION)

        job = await cancel_background_job(store.jobs[job_id], store, registry_of(tool))

        assert job["status"] == "cancelled" and tool.cancelled == []


@pytest.mark.asyncio
class TestPartialCollection:
    async def test_finished_parts_are_stored_once_while_the_job_runs(self, storage_service):
        store = InMemoryJobStore()
        tool = ChainedTool([JobPoll("running", progress={"chunks": ["c0"]}),
                            JobPoll("running", progress={"chunks": ["c0", "c1"]})])
        job_id = await submitted(store, tool)
        replicas = [JobReconciler(registry_of(tool), store, scope_for(storage_service)) for _ in range(2)]

        await asyncio.gather(*(r.tick() for r in replicas))
        await asyncio.gather(*(r.tick() for r in replicas))

        assert tool.partials == [["c0"], ["c1"]]
        assert store.jobs[job_id]["result"]["stored"] == ["c0", "c1"]
        assert store.jobs[job_id]["status"] == "running"


@pytest.mark.asyncio
class TestResume:
    async def test_a_lost_job_is_resubmitted_under_the_same_row(self, storage_service):
        store = InMemoryJobStore()
        tool = ChainedTool([JobPoll("missing")])
        job_id = await submitted(store, tool)
        reconciler = JobReconciler(registry_of(tool), store, scope_for(storage_service))

        await reconciler.tick()

        row = store.jobs[job_id]
        assert tool.resumed == ["up-1"]
        assert row["status"] == "queued_upstream" and row["upstream_job_id"] == "up-resumed-1"
        assert row["result"]["resume"]["attempts"] == 1
        assert [w["code"] for w in row["progress"]["warnings"]] == ["resumed"]
        assert "from chunk 1" in row["progress"]["warnings"][0]["message"]

        assert row["result"]["resume"]["superseded"] == ["up-1"]
        tool.polls = [JobPoll("running", warnings=[{"code": "cpu_fallback"}])]
        tool.cancelled.clear()
        await reconciler.tick()
        # The replaced run is stopped once the service answers again, then forgotten.
        assert tool.cancelled == ["up-1"] and store.jobs[job_id]["result"]["resume"]["superseded"] == []
        # The note survives the service's own progress reports.
        assert [w["code"] for w in store.jobs[job_id]["progress"]["warnings"]] == ["resumed", "cpu_fallback"]

    async def test_resuming_stops_after_max_resumes(self, storage_service, monkeypatch):
        from api.jobs import reconciler as reconciler_module

        monkeypatch.setattr(reconciler_module, "MAX_RESUMES", 2)
        store = InMemoryJobStore()
        tool = ChainedTool([JobPoll("missing")])
        job_id = await submitted(store, tool)
        reconciler = JobReconciler(registry_of(tool), store, scope_for(storage_service))

        for _ in range(3):
            await reconciler.tick()

        assert len(tool.resumed) == 2
        assert store.jobs[job_id]["status"] == "failed" and "resumed 2 times" in store.jobs[job_id]["error"]

    async def test_a_short_outage_is_waited_out_and_a_long_one_resumes(self, storage_service):
        from api.jobs import reconciler as reconciler_module

        store = InMemoryJobStore()
        tool = ChainedTool([ConnectionError("refused")])
        job_id = await submitted(store, tool)
        reconciler = JobReconciler(registry_of(tool), store, scope_for(storage_service))
        now = [0.0]
        reconciler.clock = lambda: now[0]

        for _ in range(MAX_POLL_FAILURES + 5):  # many failed polls, but a short time
            await reconciler.tick()
        now[0] = reconciler_module.RESUMABLE_OUTAGE_S - 1
        await reconciler.tick()
        assert store.jobs[job_id]["status"] == "queued_upstream" and tool.resumed == []

        now[0] = reconciler_module.RESUMABLE_OUTAGE_S
        await reconciler.tick()
        assert tool.resumed == ["up-1"]

    async def test_a_tool_that_cannot_resume_fails_as_before(self, storage_service):
        store = InMemoryJobStore()
        tool = ChainedTool([JobPoll("missing")], can_resume=False)
        job_id = await submitted(store, tool)

        await JobReconciler(registry_of(tool), store, scope_for(storage_service)).tick()

        assert store.jobs[job_id]["status"] == "failed" and tool.resumed == []

    async def test_during_an_outage_a_failed_resume_is_retried_then_given_up_on(self, storage_service):
        from api.jobs import reconciler as reconciler_module

        store = InMemoryJobStore()
        tool = ChainedTool([ConnectionError("refused")])
        tool.resume_error = BackgroundSubmitError("The MD service is unreachable")
        job_id = await submitted(store, tool)
        reconciler = JobReconciler(registry_of(tool), store, scope_for(storage_service))
        now = [0.0]
        reconciler.clock = lambda: now[0]

        await reconciler.tick()
        for minute in range(1, 25):
            now[0] = minute * 60.0
            await reconciler.tick()
        assert store.jobs[job_id]["status"] == "queued_upstream"
        assert tool.cancelled  # the old run is stopped before each attempt

        tool.resume_error = None
        await reconciler.tick()
        assert tool.resumed == ["up-1"] and store.jobs[job_id]["upstream_job_id"] == "up-resumed-1"

    async def test_an_outage_that_never_ends_fails_the_job(self, storage_service):
        from api.jobs import reconciler as reconciler_module

        store = InMemoryJobStore()
        tool = ChainedTool([ConnectionError("refused")])
        tool.resume_error = BackgroundSubmitError("The MD service is unreachable")
        job_id = await submitted(store, tool)
        reconciler = JobReconciler(registry_of(tool), store, scope_for(storage_service))
        now = [0.0]
        reconciler.clock = lambda: now[0]

        await reconciler.tick()
        now[0] = 3 * reconciler_module.RESUMABLE_OUTAGE_S
        await reconciler.tick()

        assert store.jobs[job_id]["status"] == "failed" and "could not be resumed" in store.jobs[job_id]["error"]

    async def test_step_job_renews_lease_via_heartbeat_while_step_runs(self, storage_service):
        import asyncio
        from api.tools.base import BackgroundTool, JobPoll, JobStep, SubmittedJob

        class SlowStepTool(BackgroundTool):
            name = "slow_step_tool"
            job_type = "SlowStep"

            @property
            def step_based(self) -> bool:
                return True

            @property
            def service_url(self) -> str:
                return "http://unused"

            def get_schema(self):
                return {"type": "function", "function": {"name": self.name, "parameters": {"type": "object", "properties": {}}}}

            async def submit(self, arguments):
                return SubmittedJob(upstream_id="up-slow", message="submitted", progress={})

            async def step(self, job, storage):
                await asyncio.sleep(0.22)
                return JobStep(done=True, progress={"fraction": 1.0})

            async def collect(self, job, storage, poll: JobPoll):
                return {"ok": True}

        store = InMemoryJobStore()
        claim_calls: list[tuple[str, str, float]] = []
        orig_claim = store.claim

        async def tracked_claim(jid, owner, lease_s):
            claim_calls.append((jid, owner, lease_s))
            return await orig_claim(jid, owner, lease_s)

        store.claim = tracked_claim  # type: ignore[method-assign]
        tool = SlowStepTool()
        job_id = await submitted(store, tool)
        reconciler = JobReconciler(registry_of(tool), store, scope_for(storage_service))
        reconciler._lease_renew_interval_s = 0.06

        await reconciler.tick()
        await reconciler.wait_for_steps()

        assert store.jobs[job_id]["status"] == "completed"
        # Initial tick claim + step entry claim + at least 2 heartbeat renewals during 0.22s sleep
        assert len(claim_calls) >= 4
