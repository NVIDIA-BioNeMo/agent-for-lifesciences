# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for training schema parity and shared sandbox router."""

import base64
import sys
import types

import httpx
import pytest
from fastapi import FastAPI

from api.sandbox import sandbox_router, set_sandbox_storage_resolver
from api.sandbox.session import SandboxSessionManager
from api.storage import (
    DataStorageService,
    InMemoryDataArtifactRepository,
    SessionScopedStorage,
)
from api.training.dataset_adapter import (
    DEFAULT_SYSTEM_PROMPT,
    _FALLBACK_TOOL_SCHEMAS,
    get_training_tool_schemas,
)


class _InMemoryAsyncRedis:
    """Minimal async Redis stub matching SandboxSessionManager's key/TTL ops."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}
        self._ttls: dict[str, int] = {}

    async def get(self, key: str):
        return self._store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None):
        self._store[key] = value
        if ex is not None:
            self._ttls[key] = ex
        return True

    async def delete(self, key: str):
        existed = key in self._store
        self._store.pop(key, None)
        self._ttls.pop(key, None)
        return 1 if existed else 0

    async def ttl(self, key: str) -> int:
        return self._ttls.get(key, 600)


class TestDatasetAdapterSchemaParity:
    """Ensure fallback schemas and training prompts cannot drift from live tools."""

    def test_fallback_tool_schemas_match_live_training_tool_schemas(self):
        live = {s["name"]: s for s in get_training_tool_schemas()}
        fallback = {s["name"]: s for s in _FALLBACK_TOOL_SCHEMAS}

        assert set(fallback.keys()) == set(live.keys()) == {
            "vina_dock",
            "python_execute",
            "molecule_info",
            "structure_query",
            "visualize_pdb",
        }

        for tool_name, live_schema in live.items():
            fb_schema = fallback[tool_name]
            live_params = live_schema["parameters"]
            fb_params = fb_schema["parameters"]
            assert set(fb_params["properties"].keys()) == set(
                live_params["properties"].keys()
            ), f"parameter mismatch on {tool_name}"
            assert sorted(fb_params.get("required", [])) == sorted(
                live_params.get("required", [])
            ), f"required mismatch on {tool_name}"

    def test_default_system_prompt_guards_against_aevom_helper_misuse(self):
        assert "Do NOT invent tool names" in DEFAULT_SYSTEM_PROMPT
        assert "single reference string" in DEFAULT_SYSTEM_PROMPT
        assert "[0]" in DEFAULT_SYSTEM_PROMPT


class TestSharedSandboxRouterInMemoryResolver:
    """Verify production sandbox_router mounted with training's in-memory storage resolver."""

    @pytest.fixture
    def training_sandbox_env(self, monkeypatch):
        fake_redis = _InMemoryAsyncRedis()
        mgr = SandboxSessionManager()
        monkeypatch.setitem(
            sys.modules,
            "api.redis",
            types.SimpleNamespace(get_redis=lambda: fake_redis),
        )
        monkeypatch.setattr("api.sandbox.routes.get_session_manager", lambda: mgr)
        monkeypatch.setattr("api.sandbox.session.get_session_manager", lambda: mgr)

        sessions: dict[str, SessionScopedStorage] = {}
        set_sandbox_storage_resolver(lambda client_sid: sessions.get(client_sid))

        app = FastAPI()
        app.include_router(sandbox_router)

        try:
            yield app, mgr, sessions
        finally:
            set_sandbox_storage_resolver(None)

    @pytest.mark.asyncio
    async def test_preloaded_refs_and_binary_array_roundtrip_and_isolation(
        self, training_sandbox_env
    ):
        app, mgr, sessions = training_sandbox_env

        # Episode A: per-episode InMemoryDataArtifactRepository + preloaded SDF
        repo_a = InMemoryDataArtifactRepository()
        storage_a = SessionScopedStorage(
            DataStorageService(repository=repo_a), "ep_a", read_shared=True
        )
        await repo_a.create(
            artifact_id="sdf_a1b2c3d4",
            data_type="sdf",
            content=b"PRELOADED_SDF_BYTES_0123456789",
            session_id="ep_a",
            metadata={"session_id": "ep_a"},
            description="Preloaded winner",
        )
        sessions["ep_a"] = storage_a

        # Episode B: isolated episode storage
        repo_b = InMemoryDataArtifactRepository()
        sessions["ep_b"] = SessionScopedStorage(
            DataStorageService(repository=repo_b), "ep_b", read_shared=True
        )

        # Preloaded artifact appears in list_artifacts() for [STORAGE STATE] + allowed_refs
        listed_a = await storage_a.list_artifacts()
        assert [a["reference"] for a in listed_a] == ["sdf_a1b2c3d4"]

        sb_a = await mgr.create_session(
            allowed_refs={"sdf_a1b2c3d4"}, client_session_id="ep_a"
        )
        sb_b = await mgr.create_session(allowed_refs=set(), client_session_id="ep_b")

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            # 1. Full read of preloaded ref
            resp = await client.get(
                "/api/sandbox/data/sdf_a1b2c3d4",
                headers={"X-Sandbox-Session": sb_a.id},
            )
            assert resp.status_code == 200
            assert resp.content == b"PRELOADED_SDF_BYTES_0123456789"

            # 2. HTTP Range streaming works on training's shared router
            partial = await client.get(
                "/api/sandbox/data/sdf_a1b2c3d4",
                headers={
                    "X-Sandbox-Session": sb_a.id,
                    "Range": "bytes=0-8",
                },
            )
            assert partial.status_code == 206
            assert partial.content == b"PRELOADED"

            # 3. Binary array store via content_base64 (aevom.store_array)
            raw_npz = b"\x93NUMPY\x01\x00binary_payload_xyz"
            store_resp = await client.post(
                "/api/sandbox/store",
                headers={"X-Sandbox-Session": sb_a.id},
                json={
                    "data_type": "array",
                    "content_base64": base64.b64encode(raw_npz).decode("ascii"),
                    "description": "test array",
                },
            )
            assert store_resp.status_code == 200
            store_body = store_resp.json()
            assert store_body["success"] is True
            array_ref = store_body["reference"]
            assert array_ref.startswith("array_")

            # Newly stored array ref is immediately readable in Episode A
            arr_get = await client.get(
                f"/api/sandbox/data/{array_ref}",
                headers={"X-Sandbox-Session": sb_a.id},
            )
            assert arr_get.status_code == 200
            assert arr_get.content == raw_npz

            # 4. Cross-episode isolation: Episode B cannot read Episode A's refs
            forbidden = await client.get(
                f"/api/sandbox/data/{array_ref}",
                headers={"X-Sandbox-Session": sb_b.id},
            )
            assert forbidden.status_code == 403


class TestDatasetAdapterMaxOutputTokens:
    """Verify generated training tasks default to 8192 max_output_tokens."""

    @staticmethod
    def _make_pair(tmp_path):
        from api.training.dataset_adapter import MoleculePair

        rec_pdb = tmp_path / "receptor.pdb"
        rec_pdbqt = tmp_path / "receptor.pdbqt"
        win = tmp_path / "winner.sdf"
        los = tmp_path / "loser.sdf"
        rec_pdb.write_text("ATOM\nEND\n")
        rec_pdbqt.write_text("ATOM\nEND\n")
        win.write_text("winner\n$$$$\n")
        los.write_text("loser\n$$$$\n")
        return MoleculePair(
            complex_id="1abc_complex",
            pdb_id="1ABC",
            winner_sdf_path=win,
            winner_smiles="CCO",
            winner_vina=-9.0,
            winner_metrics={"smiles": "CCO", "vina_score": -9.0},
            loser_sdf_path=los,
            loser_smiles="CCC",
            loser_vina=-6.0,
            loser_metrics={"smiles": "CCC", "vina_score": -6.0},
            sabotage_type="loss_of_hbond",
            pattern_name="loss_of_hbond",
            modification_desc="Removed OH group",
            focus_atom_idx=2,
            smarts_pattern="[OX2H]",
            tanimoto_similarity=0.75,
            delta_vina=3.0,
            receptor_pdbqt_path=rec_pdbqt,
            receptor_pdb_path=rec_pdb,
            box_center=[1.0, 2.0, 3.0],
            box_size=[20.0, 20.0, 20.0],
        )

    def test_pair_to_task_defaults_to_8192_max_output_tokens(self, tmp_path):
        from api.training.dataset_adapter import (
            CDDDatasetAdapter,
            DEFAULT_MAX_OUTPUT_TOKENS,
        )

        assert DEFAULT_MAX_OUTPUT_TOKENS == 8192
        adapter = CDDDatasetAdapter(dataset_path=tmp_path)
        task = adapter.pair_to_task(self._make_pair(tmp_path), task_idx=0)
        assert task.responses_create_params["max_output_tokens"] == 8192

    def test_pair_to_task_respects_custom_and_none_max_output_tokens(self, tmp_path):
        from api.training.dataset_adapter import CDDDatasetAdapter

        pair = self._make_pair(tmp_path)
        custom = CDDDatasetAdapter(
            dataset_path=tmp_path, max_output_tokens=12288
        ).pair_to_task(pair, task_idx=0)
        assert custom.responses_create_params["max_output_tokens"] == 12288

        omitted = CDDDatasetAdapter(
            dataset_path=tmp_path, max_output_tokens=None
        ).pair_to_task(pair, task_idx=0)
        assert "max_output_tokens" not in omitted.responses_create_params
