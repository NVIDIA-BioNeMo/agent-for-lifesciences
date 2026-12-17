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

"""Saving a session to a state file and loading it into a new one.

Three claims carry the feature. A loaded file is the same session: the
artifacts, the transcript the model will read next turn, the findings, the
Task strip and the viewer all come back. It is a *copy*: the saved session may
still exist, so every reference and job id is new, and no old one survives
anywhere it could be followed. And the file is untrusted: a file from another
aevom, a hand-edited one or one that is not a state file at all is refused
with a reason, before anything is written.
"""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from datetime import datetime, timezone

import pytest
import pytest_asyncio
from api.auth import deps
from api.auth.ownership import SessionOwnership
from api.db.models import (
    Base,
    Candidate,
    Conversation,
    ConversationCompaction,
    DataArtifact,
    Finding,
    Job,
    JobStatus,
    Message,
    Turn,
)
from api.selections import get_available_selections, register_selection
from api.session_state import routes as state_routes
from api.session_state.export import build_export
from api.session_state.importer import (
    STILL_RUNNING_ERROR,
    StateFileError,
    import_state,
    open_state,
    spool_upload,
)
from api.session_state.refs import RefMap
from api.session_state.version import (
    STATE_VERSION,
    StateVersionError,
    check_version,
    format_version,
    migrate,
)
from api.storage import blobs as blob_module
from api.storage import scoped_storage
from api.storage.scoped import SessionScopedStorage
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

pytest.importorskip("aiosqlite", reason="async SQLite driver for the DB-free suite")


@compiles(JSONB, "sqlite")
def _jsonb_as_json(element, compiler, **kw):  # pragma: no cover - trivial
    return "JSON"


@compiles(UUID, "sqlite")
def _uuid_as_char(element, compiler, **kw):  # pragma: no cover - trivial
    return "CHAR(36)"


SOURCE = "11111111-1111-4111-8111-111111111111"
TARGET = "22222222-2222-4222-8222-222222222222"
SAVED_AT = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)

PDB = b"ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00 20.00           N\nEND\n"


class FakeRedis:
    def __init__(self):
        self.store: dict[str, str] = {}

    async def set(self, key, value, ex=None, nx=False):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    async def get(self, key):
        return self.store.get(key)

    async def expire(self, key, seconds):
        return key in self.store

    async def delete(self, key):
        return self.store.pop(key, None) is not None


@pytest_asyncio.fixture
async def factory():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
def redis():
    return FakeRedis()


@pytest.fixture(autouse=True)
def no_blob_store(monkeypatch):
    monkeypatch.setattr(blob_module, "_backend", None)
    monkeypatch.setattr(blob_module, "_configured", True)


async def _seed(factory, redis) -> dict:
    """A session with one of everything a state file carries, all naming each other."""
    async with factory() as db:
        storage = scoped_storage(db, SOURCE)
        pdb = await storage.store("pdb", PDB, {"source": "upload"}, description="Receptor")
        selection = await storage.store(
            "selection",
            json.dumps({"atoms": [], "atom_count": 0, "residue_count": 0, "parent": pdb}).encode(),
            {"parent_ref": pdb},
        )
        pose = await storage.store("sdf", b"pose\n$$$$\n", {"parent_ref": pdb}, description=f"Docked into {pdb}")
        await db.execute(
            DataArtifact.__table__.update().where(DataArtifact.id == pdb).values(created_at=SAVED_AT)
        )

        conversation = Conversation(session_id=SOURCE, model_id="model-a")
        db.add(conversation)
        await db.flush()
        turn = Turn(conversation_id=conversation.id, seq=1)
        db.add(turn)
        await db.flush()
        db.add_all(
            [
                Message(turn_id=turn.id, seq=0, role="user", content=f"Dock into {pdb}"),
                Message(
                    turn_id=turn.id,
                    seq=1,
                    role="assistant",
                    content="",
                    tool_calls=[{"id": "call_1", "name": "vina_dock", "args": {"receptor_pdb_ref": pdb}}],
                ),
                Message(turn_id=turn.id, seq=2, role="tool", content=f"Stored as {pose}", tool_call_id="call_1", name="vina_dock"),
                Message(turn_id=turn.id, seq=3, role="assistant", content=f"Pose {pose} scores -9.5"),
            ]
        )
        db.add(
            ConversationCompaction(
                conversation_id=conversation.id,
                through_turn_seq=1,
                content=f"[CONVERSATION SUMMARY through T1]\nDocked into {pdb}; best pose {pose}.",
                model_id="model-a",
                estimated_tokens=20,
            )
        )
        db.add(
            Finding(
                session_id=SOURCE,
                conversation_id=conversation.id,
                tool_name="vina_dock",
                arguments={"receptor_pdb_ref": pdb},
                input_refs=[pdb],
                output_refs=[pose],
                scalars={"affinity_kcal_mol": -9.5},
                summary=f"{pose}: -9.5",
            )
        )
        db.add(Candidate(session_id=SOURCE, smiles="CCO", origin="vina_dock", scores={"affinity": -9.5}))
        done = Job(
            tool_name="md_equilibrate",
            status=JobStatus.COMPLETED,
            arguments={"structure_ref": pdb},
            result={"topology_ref": pdb},
            session_id=SOURCE,
            job_type="MDeq",
        )
        running = Job(tool_name="md_simulate", status=JobStatus.RUNNING, arguments={}, session_id=SOURCE, job_type="MDsm")
        db.add_all([done, running])
        await db.flush()
        running.depends_on_job_id = done.id
        await db.commit()
        ids = {"pdb": pdb, "selection": selection, "pose": pose, "done": str(done.id), "running": str(running.id)}

    await register_selection(
        redis, SOURCE, selection, "", "select", 0, 0, "picked", provenance="user", parent=pdb, role="hotspot"
    )
    return ids


async def _export_bytes(factory, redis, viewer=None) -> bytes:
    async with factory() as db:
        export = await build_export(db, SOURCE, viewer, redis)
    return b"".join([chunk async for chunk in export.stream(factory)])


async def _round_trip(factory, redis, viewer=None):
    ids = await _seed(factory, redis)
    data = await _export_bytes(factory, redis, viewer)
    loaded = open_state(io.BytesIO(data))
    async with factory() as db:
        result = await import_state(db, loaded, TARGET, redis)
    return ids, result


def _state_file(manifest: dict | None = None, members: dict | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        if manifest is not None:
            archive.writestr("manifest.json", json.dumps(manifest))
        for name, content in (members or {}).items():
            archive.writestr(name, content if isinstance(content, (str, bytes)) else json.dumps(content))
    return buffer.getvalue()


def _manifest(**overrides) -> dict:
    return {"format": "aevom-state", "state_version": format_version(), "app_version": "v9.9.9", **overrides}


class TestVersionGate:
    def test_the_same_version_loads_without_comment(self):
        assert check_version({"state_version": "1.0"}, current=(1, 0)) == ((1, 0), [])

    def test_an_older_minor_loads_without_comment(self):
        assert check_version({"state_version": "1.0"}, current=(1, 3))[1] == []

    def test_a_newer_minor_loads_with_a_warning(self):
        version, warnings = check_version({"state_version": "1.4", "app_version": "v2.0"}, current=(1, 0))
        assert version == (1, 4)
        assert "newer aevom (v2.0" in warnings[0]

    def test_a_newer_major_is_refused_and_says_who_wrote_it(self):
        with pytest.raises(StateVersionError, match=r"newer aevom \(v3\.1, state format 2\.0\)"):
            check_version({"state_version": "2.0", "app_version": "v3.1"}, current=(1, 0))

    def test_a_major_below_the_oldest_supported_is_refused(self):
        with pytest.raises(StateVersionError, match="no longer reads"):
            check_version({"state_version": "0.9"}, current=(1, 0))

    @pytest.mark.parametrize("raw", [None, "", "1", "1.0.0", "v1.0", 1.0])
    def test_a_malformed_version_is_refused(self, raw):
        with pytest.raises(StateVersionError, match="MAJOR.MINOR"):
            check_version({"state_version": raw})

    def test_an_older_major_is_upgraded_through_each_migration(self):
        steps = {
            1: lambda doc: {**doc, "trail": doc.get("trail", []) + [1]},
            2: lambda doc: {**doc, "trail": doc["trail"] + [2]},
        }
        upgraded = migrate({"session": {}}, (1, 5), current=(3, 0), migrations=steps)
        assert upgraded["trail"] == [1, 2]

    def test_a_missing_migration_is_refused_rather_than_skipped(self):
        with pytest.raises(StateVersionError, match="No upgrade"):
            migrate({}, (1, 0), current=(2, 0), migrations={})

    def test_the_current_major_needs_no_migration(self):
        assert migrate({"x": 1}, STATE_VERSION) == {"x": 1}


class TestRefMap:
    def test_whole_tokens_are_renamed(self):
        refs = RefMap({"sdf_abcd1234": "sdf_99999999"})
        assert refs.text("see sdf_abcd1234.") == "see sdf_99999999."

    def test_a_record_reference_keeps_its_record(self):
        assert RefMap({"sdf_abcd1234": "sdf_99999999"}).text("sdf_abcd1234:7") == "sdf_99999999:7"

    def test_a_longer_identifier_is_left_alone(self):
        refs = RefMap({"sdf_abcd1234": "sdf_99999999"})
        assert refs.text("sdf_abcd12345 xsdf_abcd1234") == "sdf_abcd12345 xsdf_abcd1234"

    def test_trees_are_rewritten_keys_and_all(self):
        refs = RefMap({"pdb_00000001": "pdb_11111111"})
        tree = {"pdb_00000001": ["pdb_00000001", {"ref": "pdb_00000001"}, 3, None]}
        assert refs.tree(tree) == {"pdb_11111111": ["pdb_11111111", {"ref": "pdb_11111111"}, 3, None]}


@pytest.mark.asyncio
class TestRoundTrip:
    async def test_every_artifact_comes_back_with_its_bytes_under_a_new_reference(self, factory, redis):
        ids, _ = await _round_trip(factory, redis)
        async with factory() as db:
            rows = (await db.execute(select(DataArtifact).where(DataArtifact.session_id == TARGET))).scalars().all()
            storage = scoped_storage(db, TARGET)
            by_type = {row.data_type: row for row in rows}
            assert set(by_type) == {"pdb", "selection", "sdf"}
            assert not {row.id for row in rows} & {ids["pdb"], ids["selection"], ids["pose"]}
            assert await storage.retrieve(by_type["pdb"].id) == PDB
            assert by_type["pdb"].description == "Receptor"
            assert by_type["pdb"].metadata_json["session_id"] == TARGET

    async def test_creation_times_are_kept(self, factory, redis):
        await _round_trip(factory, redis)
        async with factory() as db:
            pdb = (
                await db.execute(select(DataArtifact).where(DataArtifact.session_id == TARGET, DataArtifact.data_type == "pdb"))
            ).scalar_one()
        assert pdb.created_at.replace(tzinfo=timezone.utc) == SAVED_AT

    async def test_the_saved_session_is_untouched(self, factory, redis):
        ids, _ = await _round_trip(factory, redis)
        async with factory() as db:
            assert await scoped_storage(db, SOURCE).retrieve(ids["pdb"]) == PDB

    async def test_no_old_reference_or_id_survives_anywhere(self, factory, redis):
        ids = await _seed(factory, redis)
        viewer = {"scene": {"kind": "trajectory", "job_id": ids["done"]}, "picker": {"layers": [{"committedRef": ids["selection"]}]}}
        data = await _export_bytes(factory, redis, viewer)
        async with factory() as db:
            result = await import_state(db, open_state(io.BytesIO(data)), TARGET, redis)
        old = set(ids.values()) | {SOURCE}
        async with factory() as db:
            dumped = json.dumps(
                {
                    "artifacts": [
                        (row.id, row.metadata_json, row.description)
                        for row in (await db.execute(select(DataArtifact).where(DataArtifact.session_id == TARGET))).scalars()
                    ],
                    "contents": [
                        (await scoped_storage(db, TARGET).retrieve(row.id)).decode()
                        for row in (await db.execute(select(DataArtifact).where(DataArtifact.session_id == TARGET))).scalars()
                    ],
                    "messages": [
                        (m.content, m.tool_calls)
                        for m in (await db.execute(select(Message))).scalars()
                        if m.turn_id in await _turn_ids(db, TARGET)
                    ],
                    "findings": [
                        f.to_dict() for f in (await db.execute(select(Finding).where(Finding.session_id == TARGET))).scalars()
                    ],
                    "jobs": [j.to_dict() for j in (await db.execute(select(Job).where(Job.session_id == TARGET))).scalars()],
                    "selections": [s.to_dict() for s in await get_available_selections(redis, TARGET)],
                    "viewer": result.viewer,
                },
                default=str,
            )
        assert [ref for ref in old if ref in dumped] == []

    async def test_the_transcript_reads_back_for_the_next_turn(self, factory, redis):
        from api.conversations import ConversationStore

        ids, result = await _round_trip(factory, redis)
        async with factory() as db:
            transcript = await ConversationStore(db).get_transcript(TARGET)
        assert [m["role"] for m in transcript] == ["user", "assistant", "tool", "assistant"]
        new_pdb = transcript[1]["tool_calls"][0]["args"]["receptor_pdb_ref"]
        assert new_pdb.startswith("pdb_") and new_pdb != ids["pdb"]
        assert transcript[0]["content"] == f"Dock into {new_pdb}"
        assert result.model_id == "model-a"

    async def test_compactions_come_back_with_their_refs_rewritten(self, factory, redis):
        from api.conversations import ConversationStore

        ids, _ = await _round_trip(factory, redis)
        async with factory() as db:
            compaction, messages = await ConversationStore(db).get_context_transcript(TARGET)
        assert compaction["through_turn_seq"] == 1
        assert ids["pdb"] not in compaction["content"] and "pdb_" in compaction["content"]
        assert messages == [], "turns a compaction covers are not loaded into context"

    async def test_findings_keep_their_numbers_and_their_conversation(self, factory, redis):
        await _round_trip(factory, redis)
        async with factory() as db:
            finding = (await db.execute(select(Finding).where(Finding.session_id == TARGET))).scalar_one()
            conversation = (await db.execute(select(Conversation).where(Conversation.session_id == TARGET))).scalar_one()
        assert finding.scalars == {"affinity_kcal_mol": -9.5}
        assert finding.conversation_id == conversation.id

    async def test_candidates_come_back(self, factory, redis):
        await _round_trip(factory, redis)
        async with factory() as db:
            candidate = (await db.execute(select(Candidate).where(Candidate.session_id == TARGET))).scalar_one()
        assert candidate.smiles == "CCO" and candidate.scores == {"affinity": -9.5}

    async def test_jobs_get_new_ids_and_a_running_one_comes_back_cancelled(self, factory, redis):
        ids, result = await _round_trip(factory, redis)
        async with factory() as db:
            jobs = {j.tool_name: j for j in (await db.execute(select(Job).where(Job.session_id == TARGET))).scalars()}
            pdb = (
                await db.execute(select(DataArtifact).where(DataArtifact.session_id == TARGET, DataArtifact.data_type == "pdb"))
            ).scalar_one()
        done, running = jobs["md_equilibrate"], jobs["md_simulate"]
        assert str(done.id) != ids["done"] and done.status == JobStatus.COMPLETED
        assert done.result == {"topology_ref": pdb.id}
        assert running.status == JobStatus.CANCELLED and running.error == STILL_RUNNING_ERROR
        assert running.depends_on_job_id == done.id
        assert done.notified_at is not None and running.notified_at is not None
        assert any("still running" in w for w in result.warnings)

    async def test_selections_and_roles_are_registered_under_their_new_references(self, factory, redis):
        await _round_trip(factory, redis)
        (selection,) = await get_available_selections(redis, TARGET)
        async with factory() as db:
            new_ref = (
                await db.execute(
                    select(DataArtifact.id).where(DataArtifact.session_id == TARGET, DataArtifact.data_type == "selection")
                )
            ).scalar_one()
        assert selection.reference == new_ref and selection.role == "hotspot" and selection.provenance == "user"

    async def test_the_viewer_comes_back_renamed(self, factory, redis):
        ids = await _seed(factory, redis)
        data = await _export_bytes(factory, redis, viewer={"scene": {"kind": "trajectory", "job_id": ids["done"]}})
        async with factory() as db:
            result = await import_state(db, open_state(io.BytesIO(data)), TARGET, redis)
            job = (await db.execute(select(Job).where(Job.session_id == TARGET, Job.tool_name == "md_equilibrate"))).scalar_one()
        assert result.viewer == {"scene": {"kind": "trajectory", "job_id": str(job.id)}}

    async def test_the_same_file_loads_twice(self, factory, redis):
        await _seed(factory, redis)
        data = await _export_bytes(factory, redis)
        for target in (TARGET, str(uuid.uuid4())):
            async with factory() as db:
                await import_state(db, open_state(io.BytesIO(data)), target, redis)

    async def test_summary_dag_nodes_round_trip_with_remapped_ids_and_load_twice(
        self, factory, redis
    ):
        from api.conversations.store import ConversationStore
        from api.db.models import ConversationSummaryNode

        ids = await _seed(factory, redis)
        async with factory() as db:
            conv = (
                await db.execute(select(Conversation).where(Conversation.session_id == SOURCE))
            ).scalar_one()
            store = ConversationStore(db)
            leaf1 = await store.record_summary_node(
                conv.id,
                kind="leaf",
                depth=0,
                min_turn_seq=1,
                max_turn_seq=1,
                content=f"Prepared receptor {ids['pdb']} and docked {ids['pose']}.",
                token_count=20,
                artifact_refs=[ids["pdb"], ids["pose"]],
                model_id="model-a",
                summary_source="llm",
            )
            leaf2 = await store.record_summary_node(
                conv.id,
                kind="leaf",
                depth=0,
                min_turn_seq=2,
                max_turn_seq=2,
                content=f"Analyzed pose {ids['pose']} interactions.",
                token_count=15,
                artifact_refs=[ids["pose"]],
                model_id="model-a",
                summary_source="llm",
            )
            condensed = await store.record_summary_node(
                conv.id,
                kind="condensed",
                depth=1,
                min_turn_seq=1,
                max_turn_seq=2,
                content=f"Condensed T1..T2 using {ids['pdb']} and {ids['pose']} (from {leaf1['id']}).",
                token_count=25,
                artifact_refs=[ids["pdb"], ids["pose"]],
                child_ids=[leaf1["id"], leaf2["id"]],
                supersede_ids=[leaf1["id"], leaf2["id"]],
                model_id="model-a",
                summary_source="llm",
            )
            await db.commit()

        data = await _export_bytes(factory, redis)

        # Importing twice into distinct sessions must succeed with zero PK collisions.
        second_target = str(uuid.uuid4())
        for target in (TARGET, second_target):
            async with factory() as db:
                await import_state(db, open_state(io.BytesIO(data)), target, redis)

        async with factory() as db:
            target_conv = (
                await db.execute(select(Conversation).where(Conversation.session_id == TARGET))
            ).scalar_one()
            restored = (
                await db.execute(
                    select(ConversationSummaryNode)
                    .where(ConversationSummaryNode.conversation_id == target_conv.id)
                    .order_by(ConversationSummaryNode.depth, ConversationSummaryNode.min_turn_seq)
                )
            ).scalars().all()
            assert len(restored) == 3

            old_ids = {leaf1["id"], leaf2["id"], condensed["id"], ids["pdb"], ids["pose"]}
            for node in restored:
                assert node.id not in old_ids
                for old_id in old_ids:
                    assert old_id not in node.content
                    assert old_id not in (node.artifact_refs or [])
                    assert old_id not in (node.child_ids or [])
                    assert node.superseded_by_id != old_id

            leaves = [n for n in restored if n.depth == 0]
            roots = [n for n in restored if n.depth == 1]
            assert len(leaves) == 2 and len(roots) == 1
            assert set(roots[0].child_ids) == {leaves[0].id, leaves[1].id}
            assert all(leaf.superseded_by_id == roots[0].id for leaf in leaves)
            assert leaves[0].id in roots[0].content

            comp, _ = await ConversationStore(db).get_context_transcript(TARGET)
            assert comp is not None
            assert len(comp["nodes"]) == 1
            assert comp["nodes"][0]["id"] == roots[0].id
            assert comp["through_turn_seq"] == 2

    async def test_secrets_are_not_in_the_file(self, factory, redis):
        await _seed(factory, redis)
        redis.store[f"secret:{SOURCE}"] = json.dumps({"API_KEY": "sk-live-secret"})
        assert b"sk-live-secret" not in await _export_bytes(factory, redis)

    async def test_blob_backed_artifacts_stream_out_and_back_in(self, factory, redis, monkeypatch):
        monkeypatch.setattr(blob_module, "_backend", blob_module.MemoryBlobs())
        trajectory = bytes(range(256)) * 64
        async with factory() as db:
            ref = await scoped_storage(db, SOURCE).store("dcd", trajectory)
            await db.commit()
        data = await _export_bytes(factory, redis)
        async with factory() as db:
            await import_state(db, open_state(io.BytesIO(data)), TARGET, redis)
            row = (await db.execute(select(DataArtifact).where(DataArtifact.session_id == TARGET))).scalar_one()
            assert row.storage_uri and row.id != ref
            assert await scoped_storage(db, TARGET).retrieve(row.id) == trajectory


async def _turn_ids(db, session_id: str) -> set:
    conversation_ids = [c.id for c in (await db.execute(select(Conversation).where(Conversation.session_id == session_id))).scalars()]
    return {t.id for t in (await db.execute(select(Turn).where(Turn.conversation_id.in_(conversation_ids)))).scalars()}


class TestUntrustedFiles:
    def test_something_that_is_not_a_zip_is_refused(self):
        with pytest.raises(StateFileError, match="not a zip"):
            open_state(io.BytesIO(b"PK? no"))

    def test_a_zip_without_a_manifest_is_refused(self):
        with pytest.raises(StateFileError, match="no aevom manifest"):
            open_state(io.BytesIO(_state_file(None, {"notes.txt": "hi"})))

    def test_a_manifest_of_another_format_is_refused(self):
        with pytest.raises(StateFileError, match="no aevom manifest"):
            open_state(io.BytesIO(_state_file({"format": "molstar", "state_version": "1.0"})))

    def test_a_newer_major_is_a_422_that_names_the_writer(self):
        with pytest.raises(StateFileError, match="v9.9.9") as caught:
            open_state(io.BytesIO(_state_file(_manifest(state_version="2.0"))))
        assert caught.value.status_code == 422

    def test_a_newer_minor_loads_with_a_warning(self):
        loaded = open_state(io.BytesIO(_state_file(_manifest(state_version="1.99"))))
        assert loaded.warnings and "newer aevom" in loaded.warnings[0]

    def test_unknown_fields_and_entries_are_ignored(self):
        loaded = open_state(
            io.BytesIO(
                _state_file(
                    _manifest(future_field=1),
                    {"session.json": {"conversations": [], "telemetry": {"x": 1}}, "later/extra.json": "{}"},
                )
            )
        )
        assert loaded.session.conversations == []

    def test_a_malformed_record_is_refused_with_where(self):
        with pytest.raises(StateFileError, match=r"artifacts\.json.*data_type"):
            open_state(
                io.BytesIO(
                    _state_file(_manifest(), {"artifacts.json": [{"reference": "x_1", "data_type": "../../etc", "path": "a"}]})
                )
            )

    def test_a_message_with_an_unknown_role_is_refused(self):
        session = {"conversations": [{"turns": [{"seq": 1, "messages": [{"role": "root", "content": ""}]}]}]}
        with pytest.raises(StateFileError, match="session.json"):
            open_state(io.BytesIO(_state_file(_manifest(), {"session.json": session})))

    def test_too_many_entries_are_refused(self, monkeypatch):
        monkeypatch.setattr("api.session_state.importer.MAX_ENTRIES", 2)
        with pytest.raises(StateFileError, match="entries") as caught:
            open_state(io.BytesIO(_state_file(_manifest(), {"a": "1", "b": "2"})))
        assert caught.value.status_code == 413

    def test_an_archive_that_unpacks_too_large_is_refused_before_reading(self, monkeypatch):
        monkeypatch.setattr("api.session_state.importer.MAX_UNCOMPRESSED_BYTES", 100)
        with pytest.raises(StateFileError, match="unpacks"):
            open_state(io.BytesIO(_state_file(_manifest(), {"big": "x" * 1000})))

    @pytest.mark.asyncio
    async def test_an_upload_over_the_limit_is_refused_while_spooling(self):
        async def chunks():
            for _ in range(10):
                yield b"x" * 100

        with pytest.raises(StateFileError) as caught:
            await spool_upload(chunks(), limit=500)
        assert caught.value.status_code == 413

    @pytest.mark.asyncio
    async def test_artifacts_of_an_unknown_type_or_with_no_bytes_are_skipped_with_a_warning(self, factory, redis):
        data = _state_file(
            _manifest(),
            {
                "artifacts.json": [
                    {"reference": "pdb_00000001", "data_type": "pdb", "path": "artifacts/pdb_00000001"},
                    {"reference": "warp_00000001", "data_type": "warp", "path": "artifacts/warp_00000001"},
                    {"reference": "pdb_00000002", "data_type": "pdb", "path": "artifacts/pdb_00000002"},
                ],
                "artifacts/pdb_00000001": PDB,
                "artifacts/warp_00000001": b"?",
            },
        )
        async with factory() as db:
            result = await import_state(db, open_state(io.BytesIO(data)), TARGET, redis)
        assert result.counts["artifacts"] == 1
        assert len(result.warnings) == 2

    @pytest.mark.asyncio
    async def test_a_failure_part_way_writes_nothing(self, factory, redis, monkeypatch):
        await _seed(factory, redis)
        data = await _export_bytes(factory, redis)

        calls = {"n": 0}
        original = SessionScopedStorage.restore

        async def fail_second(self, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("disk full")
            return await original(self, *args, **kwargs)

        monkeypatch.setattr(SessionScopedStorage, "restore", fail_second)
        async with factory() as db:
            with pytest.raises(RuntimeError):
                await import_state(db, open_state(io.BytesIO(data)), TARGET, redis)
        async with factory() as db:
            assert (await db.execute(select(DataArtifact).where(DataArtifact.session_id == TARGET))).first() is None

    @pytest.mark.asyncio
    async def test_import_warns_when_density_map_or_trajectory_job_is_missing_from_archive(self, factory, redis):
        density_viewer = {
            "scene": {
                "kind": "event",
                "event": {
                    "type": "visualize_density",
                    "receptor": {"ref": "pdb_00000001", "format": "pdb", "data": PDB.decode()},
                    "maps": [
                        {
                            "ref": "ccp4_missing1",
                            "kind": "2fofc",
                            "label": "2mFo-DFc",
                            "url": "/api/storage/artifact/ccp4_missing1/file",
                        },
                        {
                            "ref": "ccp4_inline01",
                            "kind": "fofc",
                            "label": "Inlined map",
                            "data_base64": "AQID",
                        },
                    ],
                },
            }
        }
        data = _state_file(_manifest(), {"viewer.json": density_viewer})
        async with factory() as db:
            result = await import_state(db, open_state(io.BytesIO(data)), TARGET, redis)
        assert any("ccp4_missing1" in w and "not included" in w for w in result.warnings)
        assert not any("ccp4_inline01" in w for w in result.warnings)

        traj_viewer = {"scene": {"kind": "trajectory", "job_id": str(uuid.uuid4()), "frame": 0}}
        traj_data = _state_file(_manifest(), {"viewer.json": traj_viewer})
        async with factory() as db:
            traj_result = await import_state(db, open_state(io.BytesIO(traj_data)), str(uuid.uuid4()), redis)
        assert any("trajectory job" in w and "not included" in w for w in traj_result.warnings)


def _app(ownership, factory, redis) -> FastAPI:
    app = FastAPI()
    app.include_router(state_routes.router)
    app.dependency_overrides[deps.get_session_ownership] = lambda: ownership
    return app


@pytest.fixture
def client(factory, redis, monkeypatch):
    monkeypatch.setattr(state_routes, "get_session_factory", lambda: factory)
    monkeypatch.setattr(state_routes, "_redis_or_none", lambda: redis)
    ownership = SessionOwnership(redis)
    return TestClient(_app(ownership, factory, redis), base_url="https://testserver"), ownership


@pytest.mark.asyncio
class TestRoutes:
    async def test_save_then_load_over_http_binds_the_copy_to_the_caller(self, client, factory, redis):
        http, ownership = client
        await _seed(factory, redis)
        await ownership.bind(SOURCE, "owner-token-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        headers = {"Authorization": "Bearer owner-token-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}

        saved = http.post(f"/api/session/{SOURCE}/state/export", json={"viewer": {"camera": {"fov": 45}}}, headers=headers)
        assert saved.status_code == 200
        assert saved.headers["content-type"] == "application/zip"
        assert ".state" in saved.headers["content-disposition"]

        loaded = http.post(
            "/api/session/import", content=saved.content, headers={**headers, "Content-Type": "application/zip"}
        )
        assert loaded.status_code == 200, loaded.text
        body = loaded.json()
        assert body["viewer"] == {"camera": {"fov": 45}}
        assert body["model_id"] == "model-a"
        assert body["counts"]["artifacts"] == 3
        assert await ownership.owns(body["session_id"], "owner-token-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")

    async def test_another_owners_session_cannot_be_saved(self, client, factory, redis):
        http, ownership = client
        await ownership.bind(SOURCE, "owner-token-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        response = http.post(
            f"/api/session/{SOURCE}/state/export",
            json={},
            headers={"Authorization": "Bearer owner-token-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
        )
        assert response.status_code == 404

    async def test_saving_without_a_token_is_401(self, client):
        http, _ = client
        assert http.post(f"/api/session/{SOURCE}/state/export", json={}).status_code == 401

    async def test_a_bad_file_is_a_400_with_a_reason(self, client):
        http, _ = client
        response = http.post("/api/session/import", content=b"not a zip")
        assert response.status_code == 400
        assert "not a zip" in response.json()["detail"]

    async def test_a_declared_oversize_upload_is_refused_up_front(self, client, monkeypatch):
        http, _ = client
        monkeypatch.setattr(state_routes, "max_state_bytes", lambda: 10)
        assert http.post("/api/session/import", content=b"x" * 100).status_code == 413

    async def test_the_feature_can_be_switched_off(self, client, monkeypatch):
        http, _ = client
        monkeypatch.setattr(state_routes, "STATE_FILES_ENABLED", False)
        assert http.post("/api/session/import", content=b"x").status_code == 404

    async def test_export_returns_409_when_empty_session_references_missing_density_map(self, client):
        http, ownership = client
        await ownership.bind(SOURCE, "owner-token-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        headers = {"Authorization": "Bearer owner-token-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}
        viewer = {
            "scene": {
                "kind": "event",
                "event": {
                    "type": "visualize_density",
                    "receptor": {"ref": "pdb_deadbeef", "format": "pdb", "data": PDB.decode()},
                    "maps": [
                        {
                            "ref": "ccp4_f039bfc8",
                            "kind": "2fofc",
                            "label": "2mFo-DFc",
                            "url": "/api/storage/artifact/ccp4_f039bfc8/file",
                        }
                    ],
                },
            }
        }
        response = http.post(f"/api/session/{SOURCE}/state/export", json={"viewer": viewer}, headers=headers)
        assert response.status_code == 409
        assert "expired or been reset" in response.json()["detail"]

    async def test_export_returns_409_when_empty_session_references_missing_trajectory_job(self, client):
        http, ownership = client
        await ownership.bind(SOURCE, "owner-token-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        headers = {"Authorization": "Bearer owner-token-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}
        viewer = {"scene": {"kind": "trajectory", "job_id": str(uuid.uuid4()), "frame": 5}}
        response = http.post(f"/api/session/{SOURCE}/state/export", json={"viewer": viewer}, headers=headers)
        assert response.status_code == 409
        assert "expired or been reset" in response.json()["detail"]

    async def test_export_allows_empty_session_with_inlined_density_map(self, client):
        http, ownership = client
        await ownership.bind(SOURCE, "owner-token-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        headers = {"Authorization": "Bearer owner-token-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}
        viewer = {
            "scene": {
                "kind": "event",
                "event": {
                    "type": "visualize_density",
                    "receptor": {"ref": "pdb_deadbeef", "format": "pdb", "data": PDB.decode()},
                    "maps": [
                        {
                            "ref": "ccp4_inline01",
                            "kind": "2fofc",
                            "label": "2mFo-DFc",
                            "data_base64": "AQID",
                        }
                    ],
                },
            }
        }
        response = http.post(f"/api/session/{SOURCE}/state/export", json={"viewer": viewer}, headers=headers)
        assert response.status_code == 200
