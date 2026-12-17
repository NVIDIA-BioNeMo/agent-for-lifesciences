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

"""Tests for ``MolstarQueryTool`` (the ``structure_query`` tool).

Two execution paths, and the one that matters is the first:

``TestServerSide`` covers the query running here, against the structure
``pdb_ref`` names. The property under test is that it answers about *that*
structure and says which residues it matched, because the browser path could
do neither: it queried whatever the viewer held, and returned only counts.

``TestExecute`` covers the browser fallback, kept for a deployment with no
headless engine configured, which is also why these tests see it by default.
"""

import json
import sys
import types

import pytest

from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService
from api.tools.base import ContentType, _session_id_ctx, _storage_ctx
from api.tools.molstar_queries import MolstarQueryTool

SESSION = "sess_query"

#: Two residues of one chain, enough for a residue listing to be checkable.
STRUCTURE = (
    "ATOM      1  N   ALA A  10      11.000  12.000  13.000  1.00  0.00           N\n"
    "ATOM      2  CA  ALA A  10      12.000  12.000  13.000  1.00  0.00           C\n"
    "ATOM      3  N   TYR A  11      14.000  12.000  13.000  1.00  0.00           N\n"
    "END\n"
)


def atom(chain: str, seq: int, name: str, resname: str, atom_id: int = 1) -> dict:
    """One atom in the shape ``services/molstar-headless`` emits."""
    return {
        "name": name,
        "element": name[0],
        "id": atom_id,
        "coords": [1.0, 2.0, 3.0],
        "residue": {
            "name": resname,
            "seqNumber": seq,
            "chainId": chain,
            "insCode": "",
            "authSeqNumber": seq,
            "authChainId": chain,
            "entityType": "polymer",
        },
    }


class FakeResponse:
    """Just enough of ``httpx.Response`` for the one call under test."""

    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture
def engine(monkeypatch):
    """Stands in for the headless engine; records what it was asked."""
    import httpx

    calls: list[dict] = []
    state: dict = {"response": FakeResponse(200, {"atoms": [], "atom_count": 0})}

    class FakeClient:
        def __init__(self, *_args, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def post(self, url, json=None):
            calls.append({"url": url, "body": json or {}})
            return state["response"]

    monkeypatch.setenv("MOLSTAR_SERVICE_URL", "http://molstar-headless:8020")
    monkeypatch.setenv("AEVOM_FEAT_SERVER_SIDE_SELECTION", "true")
    # The tool imports httpx inside the call, so the client is replaced on the
    # module it imports rather than on a module-level name.
    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    return {"calls": calls, "state": state}


@pytest.fixture
def storage(monkeypatch):
    # No Redis, pinned rather than assumed: another module stubs api.redis with
    # a MagicMock at import time, and that stub outlives it in sys.modules, so
    # whether these tests saw Redis depended on which ran first. Raising is what
    # the real get_redis does with no REDIS_URL, and what the tool tolerates.
    def no_redis():
        raise RuntimeError("REDIS_URL is not configured")

    stub = types.ModuleType("api.redis")
    stub.get_redis = no_redis
    monkeypatch.setitem(sys.modules, "api.redis", stub)

    service = DataStorageService(repository=InMemoryDataArtifactRepository())
    scoped = SessionScopedStorage(service, SESSION)
    storage_token = _storage_ctx.set(scoped)
    session_token = _session_id_ctx.set(SESSION)
    yield scoped
    _storage_ctx.reset(storage_token)
    _session_id_ctx.reset(session_token)


@pytest.fixture
def tool() -> MolstarQueryTool:
    return MolstarQueryTool()


class TestSchema:
    def test_pdb_ref_is_required(self, tool):
        schema = tool.get_schema()
        params = schema["function"]["parameters"]
        assert "pdb_ref" in params["required"]
        assert "molql" in params["required"]
        assert "pdb_ref" in params["properties"]

    def test_pdb_ref_is_aevom_reference(self, tool):
        schema = tool.get_schema()
        prop = schema["function"]["parameters"]["properties"]["pdb_ref"]
        assert prop["x-aevom-reference"] == {"data_type": "pdb"}
        assert prop["type"] == "string"

    def test_description_mentions_pdb_ref(self, tool):
        schema = tool.get_schema()
        desc = schema["function"]["description"]
        assert "pdb_ref" in desc
        assert "vina_dock" in desc.lower() or "docked" in desc.lower()


class TestThroughTheRegistry:
    """The other tests set the storage context by hand; production does not.

    The registry hands storage only to tools that declare they use it, and
    while structure_query declared TEXT_ONLY every server-side query in the app
    failed with "Storage service not available" -- under tests that all passed.
    """

    @pytest.mark.asyncio
    async def test_the_registry_gives_the_query_its_storage(self, storage, engine):
        from api.tools.registry import ToolRegistry

        ref = await storage.store("pdb", STRUCTURE.encode())
        engine["state"]["response"] = FakeResponse(200, {
            "atoms": [atom("A", 10, "CA", "ALA")], "atom_count": 1, "residue_count": 1,
        })
        registry = ToolRegistry()
        registry.register(MolstarQueryTool())

        hidden = _storage_ctx.set(None)
        try:
            result = await registry.execute(
                "structure_query",
                {"pdb_ref": ref, "molql": "(sel.atom.all)"},
                storage=storage,
                session_id=SESSION,
            )
        finally:
            _storage_ctx.reset(hidden)

        assert result.content_type is not ContentType.ERROR, result.data
        assert engine["calls"], "the engine was reached, so the structure was read"

    @pytest.mark.asyncio
    async def test_a_missing_storage_says_it_is_a_server_fault_not_to_retry(self, tool, engine):
        hidden = _storage_ctx.set(None)
        try:
            result = await tool.execute({"pdb_ref": "pdb_12345678", "molql": "(sel.atom.all)"})
        finally:
            _storage_ctx.reset(hidden)

        assert result.content_type is ContentType.ERROR
        assert "retrying will not help" in result.data
        assert "python_execute" in result.data


class TestServerSide:
    """The query runs here, against the structure ``pdb_ref`` names."""

    @pytest.mark.asyncio
    async def test_the_named_structure_is_what_gets_queried(self, tool, storage, engine):
        """The defect this replaced: three queries naming three receptors were
        all answered by the one the viewer happened to hold."""
        wanted = await storage.store("pdb", STRUCTURE.encode())
        other = await storage.store("pdb", b"ATOM      1  N   GLY B   1\nEND\n")
        engine["state"]["response"] = FakeResponse(200, {
            "atoms": [atom("A", 10, "CA", "ALA")], "atom_count": 1, "residue_count": 1,
        })

        await tool.execute({"pdb_ref": wanted, "molql": "(sel.atom.all)"})

        (call,) = engine["calls"]
        assert call["url"].endswith("/query")
        assert call["body"]["pdb_data"] == STRUCTURE, "the named structure, not the other"
        assert "GLY" not in call["body"]["pdb_data"]
        assert other  # stored, and deliberately not what was sent

    @pytest.mark.asyncio
    async def test_the_matched_residues_are_named_in_the_reply(self, tool, storage, engine):
        """So reading them back costs no second python_execute call."""
        ref = await storage.store("pdb", STRUCTURE.encode())
        engine["state"]["response"] = FakeResponse(200, {
            "atoms": [
                atom("A", 10, "N", "ALA", 1),
                atom("A", 10, "CA", "ALA", 2),
                atom("A", 11, "N", "TYR", 3),
            ],
            "atom_count": 3,
            "residue_count": 2,
        })

        result = await tool.execute({"pdb_ref": ref, "molql": "(sel.atom.all)"})

        assert result.content_type == ContentType.TEXT
        assert "3 atoms in 2 residues" in result.data
        assert "A10" in result.data and "Y11" in result.data
        assert result.metadata["selection_ref"].startswith("selection_")
        assert result.metadata["selection_residue_count"] == 2

    @pytest.mark.asyncio
    async def test_the_selection_is_stored_and_readable(self, tool, storage, engine):
        ref = await storage.store("pdb", STRUCTURE.encode())
        engine["state"]["response"] = FakeResponse(200, {
            "atoms": [atom("A", 10, "CA", "ALA")], "atom_count": 1, "residue_count": 1,
        })

        result = await tool.execute(
            {"pdb_ref": ref, "molql": "(sel.atom.all)", "name": "pocket"}
        )

        stored = json.loads(
            (await storage.retrieve(result.metadata["selection_ref"])).decode()
        )
        assert stored["molql"] == "(sel.atom.all)"
        assert stored["name"] == "pocket"
        assert [a["residue"]["name"] for a in stored["atoms"]] == ["ALA"]

    @pytest.mark.asyncio
    async def test_the_viewer_is_shown_the_structure_then_the_selection(
        self, tool, storage, engine
    ):
        """Highlighting without loading would light up residue numbers of
        whatever else was on screen."""
        ref = await storage.store("pdb", STRUCTURE.encode())
        engine["state"]["response"] = FakeResponse(200, {
            "atoms": [atom("A", 10, "CA", "ALA")], "atom_count": 1, "residue_count": 1,
        })

        result = await tool.execute({"pdb_ref": ref, "molql": "(sel.atom.all)"})

        load, show = result.metadata["visualization_events"]
        assert load["type"] == "visualize_pdb"
        assert load["pdb_ref"] == ref and load["pdb"] == STRUCTURE
        assert show["type"] == "show_selection"
        assert show["pdb_ref"] == ref
        # One CA of an alanine is a partial residue, so it travels atom by atom
        # and the viewer does not light up the four atoms nobody selected.
        assert show["residues"] == []
        assert show["atoms"] == [{"chain": "A", "seq": 10, "name": "CA"}]

    @pytest.mark.asyncio
    async def test_a_whole_residue_is_shown_as_a_residue(self, tool, storage, engine):
        ref = await storage.store("pdb", STRUCTURE.encode())
        engine["state"]["response"] = FakeResponse(200, {
            "atoms": [
                atom("A", 10, name, "ALA", n)
                for n, name in enumerate(("N", "CA", "C", "O", "CB"), start=1)
            ],
            "atom_count": 5,
            "residue_count": 1,
        })

        result = await tool.execute({"pdb_ref": ref, "molql": "(sel.atom.all)"})

        show = result.metadata["visualization_events"][-1]
        assert show["residues"] == [{"chain": "A", "seq": 10}]
        assert "atoms" not in show
        assert "A10" in result.data

    @pytest.mark.asyncio
    async def test_a_rejected_expression_is_not_an_empty_result(self, tool, storage, engine):
        """A syntax error the model can fix must not read as a fact about the
        structure, which is what "matched 0 atoms" would say."""
        ref = await storage.store("pdb", STRUCTURE.encode())
        engine["state"]["response"] = FakeResponse(
            422, {"error": "MolQL query failed: unknown symbol 'in'"}
        )

        result = await tool.execute(
            {"pdb_ref": ref, "molql": "(sel.atom.res (in atom.resno [1,2]))"}
        )

        assert result.content_type == ContentType.ERROR
        assert "failed to execute" in result.data
        assert "unknown symbol" in result.data
        assert "set.has" in result.data, "and it says how to write it instead"

    @pytest.mark.asyncio
    async def test_a_query_that_matched_nothing_says_where_it_ran(
        self, tool, storage, engine
    ):
        ref = await storage.store("pdb", STRUCTURE.encode())
        engine["state"]["response"] = FakeResponse(200, {"atoms": [], "atom_count": 0})

        result = await tool.execute({"pdb_ref": ref, "molql": "(sel.atom.all)"})

        assert result.content_type == ContentType.ERROR
        assert ref in result.data

    @pytest.mark.asyncio
    async def test_a_missing_structure_is_refused_before_the_engine_is_called(
        self, tool, storage, engine
    ):
        result = await tool.execute({"pdb_ref": "pdb_nothing", "molql": "(sel.atom.all)"})

        assert result.content_type == ContentType.ERROR
        assert "pdb_nothing" in result.data
        assert engine["calls"] == []

    @pytest.mark.asyncio
    async def test_without_a_configured_engine_the_browser_answers(
        self, tool, storage, monkeypatch
    ):
        """The fallback a deployment without the headless service still has."""
        monkeypatch.delenv("MOLSTAR_SERVICE_URL", raising=False)
        ref = await storage.store("pdb", STRUCTURE.encode())

        result = await tool.execute({"pdb_ref": ref, "molql": "(sel.atom.all)"})

        assert result.content_type == ContentType.STRUCTURE_QUERY
        assert result.data["pdb_ref"] == ref

    @pytest.mark.asyncio
    async def test_the_flag_turns_the_server_side_path_off(
        self, tool, storage, engine, monkeypatch
    ):
        monkeypatch.setenv("AEVOM_FEAT_SERVER_SIDE_SELECTION", "false")
        ref = await storage.store("pdb", STRUCTURE.encode())

        result = await tool.execute({"pdb_ref": ref, "molql": "(sel.atom.all)"})

        assert result.content_type == ContentType.STRUCTURE_QUERY
        assert engine["calls"] == []


class TestExecute:
    @pytest.mark.asyncio
    async def test_execute_carries_pdb_ref_in_result_data(self, tool):
        result = await tool.execute(
            {
                "pdb_ref": "pdb_abc12345",
                "molql": "(sel.atom.res (= atom.entity-type non-polymer))",
            }
        )
        assert result.content_type == ContentType.STRUCTURE_QUERY
        assert isinstance(result.data, dict)
        assert result.data["pdb_ref"] == "pdb_abc12345"
        assert result.data["molql"].startswith("(")
        assert result.data["action"] == "select"

    @pytest.mark.asyncio
    async def test_execute_strips_whitespace_on_pdb_ref(self, tool):
        result = await tool.execute(
            {"pdb_ref": "  pdb_abc12345  ", "molql": "(x)"}
        )
        assert result.data["pdb_ref"] == "pdb_abc12345"

    @pytest.mark.asyncio
    async def test_execute_errors_when_pdb_ref_missing(self, tool):
        result = await tool.execute({"molql": "(sel.atom.atoms)"})
        assert result.content_type == ContentType.ERROR
        assert "pdb_ref" in result.data

    @pytest.mark.asyncio
    async def test_execute_errors_when_pdb_ref_blank(self, tool):
        result = await tool.execute({"pdb_ref": "   ", "molql": "(x)"})
        assert result.content_type == ContentType.ERROR
        assert "pdb_ref" in result.data

    @pytest.mark.asyncio
    async def test_execute_errors_on_missing_molql(self, tool):
        result = await tool.execute({"pdb_ref": "pdb_abc"})
        assert result.content_type == ContentType.ERROR
        assert "MolQL" in result.data

    @pytest.mark.asyncio
    async def test_execute_errors_on_unbalanced_parens(self, tool):
        result = await tool.execute(
            {"pdb_ref": "pdb_abc", "molql": "(sel.atom.atoms"}
        )
        assert result.content_type == ContentType.ERROR
        assert "parentheses" in result.data.lower()


class TestMultiHostMolstarService:
    """Multi-node comma-separated MOLSTAR_SERVICE_URL load-balancing & failover."""

    def test_molstar_service_urls_splits_comma_separated_env(self, monkeypatch):
        from api.tools.molstar_queries import molstar_service_url, molstar_service_urls

        monkeypatch.setenv(
            "MOLSTAR_SERVICE_URL",
            " http://10.0.0.1:8020/ , http://10.0.0.2:8020 , ",
        )
        assert molstar_service_urls() == [
            "http://10.0.0.1:8020",
            "http://10.0.0.2:8020",
        ]
        assert molstar_service_url() == "http://10.0.0.1:8020"

    @pytest.mark.asyncio
    async def test_failover_across_comma_separated_hosts_on_transport_and_503(
        self, tool, storage, monkeypatch
    ):
        import httpx

        monkeypatch.setenv(
            "MOLSTAR_SERVICE_URL",
            "http://down.molstar:8020,http://busy.molstar:8020,http://healthy.molstar:8020",
        )
        # Keep deterministic host order so down -> busy -> healthy are all exercised.
        monkeypatch.setattr(
            "api.tools.molstar_queries.random.shuffle", lambda urls: None
        )
        monkeypatch.setitem(
            sys.modules,
            "api.redis",
            types.SimpleNamespace(get_redis=lambda: None),
        )

        visited = []

        class MultiHostClient:
            def __init__(self, timeout=None):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, json=None):
                visited.append(url)
                if "down.molstar" in url:
                    raise httpx.ConnectError("connection refused")
                if "busy.molstar" in url:
                    return FakeResponse(503, {"error": "overloaded"})
                return FakeResponse(
                    200,
                    {
                        "atoms": [atom("A", 10, "CA", "ALA")],
                        "atom_count": 1,
                        "residue_count": 1,
                    },
                )

        monkeypatch.setattr(httpx, "AsyncClient", MultiHostClient)

        ref = await storage.store("pdb", STRUCTURE.encode())
        result = await tool.execute({"pdb_ref": ref, "molql": "(sel.atom.all)"})

        assert result.content_type == ContentType.TEXT
        assert result.metadata["selection_ref"].startswith("selection_")
        assert visited == [
            "http://down.molstar:8020/query",
            "http://busy.molstar:8020/query",
            "http://healthy.molstar:8020/query",
        ]

    @pytest.mark.asyncio
    async def test_422_bad_molql_does_not_retry_other_hosts(
        self, tool, storage, monkeypatch
    ):
        import httpx

        monkeypatch.setenv(
            "MOLSTAR_SERVICE_URL",
            "http://host1.molstar:8020,http://host2.molstar:8020",
        )
        monkeypatch.setattr(
            "api.tools.molstar_queries.random.shuffle", lambda urls: None
        )

        visited = []

        class Client422:
            def __init__(self, timeout=None):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, json=None):
                visited.append(url)
                return FakeResponse(422, {"error": "MolQL syntax error"})

        monkeypatch.setattr(httpx, "AsyncClient", Client422)

        ref = await storage.store("pdb", STRUCTURE.encode())
        result = await tool.execute({"pdb_ref": ref, "molql": "(sel.atom.bad)"})

        assert result.content_type == ContentType.ERROR
        assert len(visited) == 1
