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

"""Session data is cleared once per deploy, never by an API process starting.

Every API process used to drop the ephemeral tables as it started. That made a
dev reload lose running jobs, and with the chart's autoscaler on, a scale-up
would have wiped every active session. The reset is now a one-shot step
(``python -m api.db.reset``) that deployments run once.
"""

from pathlib import Path

import pytest
import yaml
from sqlalchemy import create_engine, text

from api.db import config as db_config
from api.db import migrate as migrate_module
from api.db import reset as reset_module
from api.storage import blobs as blobs_module
from api.storage.blobs import MemoryBlobs

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def calls(monkeypatch):
    seen = []

    async def drop():
        seen.append("drop")

    async def ensure():
        seen.append("ensure")

    monkeypatch.setattr(db_config, "drop_ephemeral_tables", drop)
    monkeypatch.setattr(db_config, "ensure_schema", ensure)
    return seen


@pytest.mark.parametrize("value,expected", [("true", True), ("1", True), ("false", False), ("no", False)])
def test_the_flag_is_read_from_the_environment(monkeypatch, value, expected):
    monkeypatch.setenv("AEVOM_RESET_EPHEMERAL_ON_START", value)
    assert db_config.reset_ephemeral_on_start() is expected


def test_resetting_on_start_is_still_the_default_for_unmigrated_entry_points(monkeypatch):
    monkeypatch.delenv("AEVOM_RESET_EPHEMERAL_ON_START", raising=False)
    assert db_config.reset_ephemeral_on_start() is True


@pytest.mark.asyncio
async def test_with_the_flag_off_starting_never_drops(monkeypatch, calls):
    monkeypatch.setenv("AEVOM_RESET_EPHEMERAL_ON_START", "false")
    await db_config.init_db()
    assert calls == ["ensure"]


@pytest.mark.asyncio
async def test_migrate_schema_only_ensures_without_dropping_or_clearing_blobs(monkeypatch, calls):
    blobs = MemoryBlobs()
    await blobs.put("sessions/s1/ccp4_1", b"map-bytes")
    monkeypatch.setattr(blobs_module, "_backend", blobs)
    monkeypatch.setattr(blobs_module, "_configured", True)

    await migrate_module.migrate_schema()

    assert calls == ["ensure"]
    assert list(blobs.objects) == ["sessions/s1/ccp4_1"]


@pytest.mark.asyncio
async def test_the_reset_clears_tables_blobs_and_md_jobs(monkeypatch, calls):
    blobs = MemoryBlobs()
    await blobs.put("sessions/s1/dcd_1", b"x")
    await blobs.put("other/keep", b"y")
    monkeypatch.setattr(blobs_module, "_backend", blobs)
    monkeypatch.setattr(blobs_module, "_configured", True)
    posted = []

    async def cancel():
        posted.append("cancel-all")

    monkeypatch.setattr(reset_module, "_cancel_md_jobs", cancel)
    monkeypatch.setenv("REDIS_URL", "")

    await reset_module.reset_ephemeral()

    assert calls == ["drop", "ensure"]
    assert list(blobs.objects) == ["other/keep"]
    assert posted == ["cancel-all"]


@pytest.mark.asyncio
async def test_the_reset_clears_redis_session_keys_and_preserves_shared_cache(monkeypatch, calls):
    import fnmatch
    import sys
    from types import SimpleNamespace

    class FakeScanRedis:
        def __init__(self, keys: dict[str, str]):
            self.store = dict(keys)

        async def scan_iter(self, match: str = "*", count: int = 200):
            for key in list(self.store):
                if fnmatch.fnmatch(key, match):
                    yield key

        async def delete(self, *keys: str) -> int:
            removed = 0
            for key in keys:
                if self.store.pop(key, None) is not None:
                    removed += 1
            return removed

    fake = FakeScanRedis(
        {
            "aevom:session_owner:s1": "tok-1",
            "sel:s1:sel_1": "{}",
            "storage:s1:idx": "{}",
            "budget:s1": "{}",
            "skill:s1": "{}",
            "skill_tools:s1": "{}",
            "secret:s1": "{}",
            "nim:s1": "{}",
            "mcp:s1": "{}",
            "aevom:msa:abc123": "keep-msa",
            "openshell:pool": "keep-sandbox",
            "aevom:blob-capacity-report": "1",
        }
    )
    monkeypatch.setattr(blobs_module, "_backend", None)
    monkeypatch.setattr(blobs_module, "_configured", True)
    monkeypatch.setenv("REDIS_URL", "redis://fake:6379/0")
    monkeypatch.setitem(sys.modules, "api.redis", SimpleNamespace(get_redis=lambda: fake))

    async def cancel():
        return None

    monkeypatch.setattr(reset_module, "_cancel_md_jobs", cancel)

    await reset_module.reset_ephemeral()

    assert calls == ["drop", "ensure"]
    assert set(fake.store) == {
        "aevom:msa:abc123",
        "openshell:pool",
        "aevom:blob-capacity-report",
    }


def test_every_model_declares_ephemerality_and_ephemeral_tables_matches():
    """Every ORM model must explicitly declare __ephemeral__: bool.

    Candidate had no foreign key to conversations, so the FK-only check below
    missed it and reset_ephemeral() left `candidates` rows behind across
    deploys. Requiring an explicit boolean on every Base subclass closes that
    whole class of omission.
    """
    from api.db.models import Base

    subclasses = []
    stack = list(Base.__subclasses__())
    while stack:
        cls = stack.pop()
        subclasses.append(cls)
        stack.extend(cls.__subclasses__())

    concrete = [cls for cls in subclasses if "__tablename__" in cls.__dict__]
    assert concrete

    for cls in concrete:
        assert "__ephemeral__" in cls.__dict__ and isinstance(
            cls.__dict__["__ephemeral__"], bool
        ), f"{cls.__name__} must explicitly set __ephemeral__ = True or False"

    expected = {cls.__tablename__ for cls in concrete if cls.__ephemeral__}
    actual = [table.name for table in db_config.ephemeral_tables()]
    assert len(actual) == len(set(actual)), "duplicate entry in ephemeral_tables()"
    assert set(actual) == expected
    assert "candidates" in expected
    assert "training_queries" not in expected


def test_every_table_that_points_at_an_ephemeral_one_is_dropped_before_it():
    """Postgres refuses to drop a table another still references.

    conversation_compactions was added with a foreign key to conversations and
    left off the list, and every `make up` then failed in the reset.
    """
    from api.db.models import Base

    order = [table.name for table in db_config.ephemeral_tables()]
    for table in Base.metadata.sorted_tables:
        for key in table.foreign_keys:
            parent = key.column.table.name
            if parent not in order:
                continue
            assert table.name in order, f"{table.name} references {parent} but is not ephemeral"
            assert order.index(table.name) < order.index(parent), (
                f"{table.name} must be dropped before {parent}"
            )


def test_schema_drift_names_missing_columns_on_both_ephemeral_and_durable_tables():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE data_artifacts (id TEXT PRIMARY KEY, data_type TEXT)"))
        conn.execute(
            text(
                "CREATE TABLE training_queries ("
                "id TEXT PRIMARY KEY, query_text TEXT NOT NULL, expected_tool TEXT, "
                "category TEXT, created_at TIMESTAMP, is_active BOOLEAN NOT NULL)"
            )
        )
        missing = db_config._schema_drift(conn)
    assert "data_artifacts.storage_uri" in missing
    assert "training_queries.oracle_prompt" in missing
    assert "training_queries.oracle_prompt_updated_at" in missing


def test_alembic_revisions_form_a_single_linear_chain_and_preserve_logging():
    import logging
    from alembic.script import ScriptDirectory

    root_logger = logging.getLogger()
    previous_level = root_logger.level
    root_logger.setLevel(logging.INFO)
    try:
        cfg = db_config._alembic_config()
        script = ScriptDirectory.from_config(cfg)
        heads = script.get_heads()
        bases = script.get_bases()
        assert len(heads) == 1, f"expected a single Alembic head, got {heads}"
        assert bases == ["0001"]
        revisions = list(script.walk_revisions(base="base", head="heads"))
        assert len(revisions) >= 14

        engine = create_engine("sqlite://")
        with engine.begin() as conn:
            db_config._run_alembic_upgrade_head(conn)
            assert db_config._schema_drift(conn) == []
            stamped = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
            assert stamped == heads[0]
        assert root_logger.level == logging.INFO
    finally:
        root_logger.setLevel(previous_level)


def test_alembic_upgrade_heals_unstamped_production_shaped_database_and_survives_reset():
    """Replicates the live K8s state: ephemeral tables at latest schema, durable
    training_queries stuck at 6-column revision 0002, and no alembic_version.
    """
    from alembic.script import ScriptDirectory
    from api.db.models import Base

    expected_head = ScriptDirectory.from_config(db_config._alembic_config()).get_current_head()
    engine = create_engine("sqlite://")

    with engine.begin() as conn:
        # 1. Pre-existing 6-column training_queries row (missing oracle_prompt*),
        # plus up-to-date ephemeral tables created by create_all, unstamped.
        conn.execute(
            text(
                "CREATE TABLE training_queries ("
                "id VARCHAR(64) PRIMARY KEY, query_text TEXT NOT NULL, "
                "expected_tool VARCHAR(256), category VARCHAR(64), "
                "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP NOT NULL, "
                "is_active BOOLEAN DEFAULT 1 NOT NULL)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO training_queries (id, query_text, expected_tool, category, is_active) "
                "VALUES ('q_001', 'Dock aspirin into COX-2', 'vina_dock', 'docking', 1)"
            )
        )
        Base.metadata.create_all(conn)
        conn.execute(
            text(
                "INSERT INTO candidates (id, session_id, smiles, origin, properties, scores, gates, failures, notes) "
                "VALUES ('00000000000000000000000000000001', 's1', 'CCO', 'test', '{}', '{}', '[]', '[]', '')"
            )
        )
        assert "training_queries.oracle_prompt" in db_config._schema_drift(conn)

        # 2. Running upgrade_head adds the missing columns without losing q_001.
        db_config._run_alembic_upgrade_head(conn)
        assert db_config._schema_drift(conn) == []
        row = conn.execute(
            text("SELECT id, query_text, oracle_prompt FROM training_queries WHERE id = 'q_001'")
        ).one()
        assert row == ("q_001", "Dock aspirin into COX-2", None)
        assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar() == expected_head

        # 3. Simulating reset_ephemeral(): drop ephemeral tables (including candidates),
        # recreate them, and re-run upgrade_head -- candidates is cleared while
        # training_queries and alembic_version survive untouched.
        for table in db_config.ephemeral_tables():
            table.drop(conn, checkfirst=True)
        Base.metadata.create_all(conn)
        db_config._run_alembic_upgrade_head(conn)

        assert conn.execute(text("SELECT COUNT(*) FROM candidates")).scalar() == 0
        assert conn.execute(text("SELECT COUNT(*) FROM training_queries")).scalar() == 1
        assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar() == expected_head
        assert db_config._schema_drift(conn) == []


@pytest.mark.asyncio
async def test_ensure_schema_on_postgresql_locks_and_upgrades_to_alembic_head(monkeypatch):
    events = []

    class FakeScalarResult:
        def __init__(self, value=1):
            self._value = value

        def scalar(self):
            return self._value

    class FakeNestedTx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

    class FakeAsyncConn:
        class dialect:
            name = "postgresql"

        async def execute(self, stmt, params=None):
            sql = str(stmt)
            if "pg_advisory_xact_lock" in sql:
                events.append(("advisory_lock", params["lock_id"]))
            elif "CREATE EXTENSION" in sql:
                events.append(("pg_trgm", None))
            return FakeScalarResult(1)

        async def run_sync(self, fn):
            name = getattr(fn, "__name__", repr(fn))
            events.append(("run_sync", name))
            if fn is db_config._schema_drift:
                return []
            return None

        def begin_nested(self):
            return FakeNestedTx()

    class FakeBeginCtx:
        async def __aenter__(self):
            return FakeAsyncConn()

        async def __aexit__(self, *_exc):
            return False

    class FakeEngine:
        def begin(self):
            return FakeBeginCtx()

    monkeypatch.setattr(db_config, "get_async_engine", lambda: FakeEngine())
    await db_config.ensure_schema()

    names = [kind if arg is None else f"{kind}:{arg}" for kind, arg in events]
    assert f"advisory_lock:{db_config._SCHEMA_INIT_ADVISORY_LOCK_ID}" in names
    assert "run_sync:create_all" in names
    assert "run_sync:_run_alembic_upgrade_head" in names
    assert names.index(f"advisory_lock:{db_config._SCHEMA_INIT_ADVISORY_LOCK_ID}") < names.index(
        "run_sync:create_all"
    )
    assert names.index("run_sync:create_all") < names.index("run_sync:_run_alembic_upgrade_head")


def test_every_deployment_turns_reset_on_start_off():
    values = yaml.safe_load((REPO / "deploy/helm/aevom/values.yaml").read_text())
    assert values["config"]["AEVOM_RESET_EPHEMERAL_ON_START"] == "false"
    for compose in ("docker-compose.yml", "docker-compose.dev.yml"):
        assert "AEVOM_RESET_EPHEMERAL_ON_START=${AEVOM_RESET_EPHEMERAL_ON_START:-false}" in (REPO / compose).read_text()


def test_the_chart_defaults_pre_upgrade_hook_to_migrate_with_opt_in_reset():
    values = yaml.safe_load((REPO / "deploy/helm/aevom/values.yaml").read_text())
    assert values["api"]["resetSessionDataOnUpgrade"] is False
    template = (REPO / "deploy/helm/aevom/templates/reset-job.yaml").read_text()
    assert "helm.sh/hook: pre-upgrade" in template
    assert "pre-install" not in template.split("*/}}")[1]
    assert "resetSessionDataOnUpgrade" in template
    assert "aevom-db-migrate" in template
    assert "api.db.migrate" in template
    assert "aevom-reset-session-data" in template
    assert "api.db.reset" in template


def test_every_make_start_target_resets_once():
    makefile = (REPO / "Makefile").read_text()
    for target in ("up:", "up-gpu:", "dev:", "dev-quick:", "dev-gpu:", "dev-gpu-quick:"):
        body = makefile.split(f"\n{target}", 1)[1].split("\n\n", 1)[0]
        assert "$(call reset-ephemeral," in body, target
