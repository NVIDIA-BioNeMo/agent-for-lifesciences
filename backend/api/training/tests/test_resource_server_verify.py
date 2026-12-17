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

"""Devcontainer-runnable regression tests for AevomResourcesServer (/verify, /execute_tool).

Loads ``training/nemo_gym_wrapper/app.py`` using a minimal in-memory stub for
``nemo_gym`` when ``nemo_gym`` is not installed in the devcontainer, and
restores ``api.redis`` globals after the test so the full ``make test-fast``
suite stays isolated.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import threading
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, ConfigDict


def _load_wrapper_module_with_stub():
    """Import training/nemo_gym_wrapper/app.py cleanly without requiring nemo_gym."""
    repo_root = Path(__file__).resolve().parents[4]
    app_path = repo_root / "training" / "nemo_gym_wrapper" / "app.py"

    existing_api_redis = sys.modules.get("api.redis")
    saved_get_redis = getattr(existing_api_redis, "get_redis", None)
    saved_redis_pool = getattr(existing_api_redis, "_redis_pool", None)

    injected_names: list[str] = []
    if existing_api_redis is None:
        fake_api_redis = types.ModuleType("api.redis")
        fake_api_redis.get_redis = lambda: None  # type: ignore[attr-defined]
        fake_api_redis._redis_pool = None  # type: ignore[attr-defined]
        sys.modules["api.redis"] = fake_api_redis
        injected_names.append("api.redis")
    if "nemo_gym" not in sys.modules:
        ng_pkg = types.ModuleType("nemo_gym")
        ng_base = types.ModuleType("nemo_gym.base_resources_server")
        ng_utils = types.ModuleType("nemo_gym.server_utils")

        class _FlexibleModel(BaseModel):
            model_config = ConfigDict(extra="allow")

        class _BaseResourcesServerConfig(_FlexibleModel):
            pass

        class _BaseSeedSessionRequest(_FlexibleModel):
            pass

        class _BaseSeedSessionResponse(_FlexibleModel):
            pass

        class _BaseVerifyRequest(_FlexibleModel):
            responses_create_params: dict = {}
            response: dict = {}

        class _BaseVerifyResponse(_FlexibleModel):
            responses_create_params: dict = {}
            response: dict = {}
            reward: float = 0.0

        class _SimpleResourcesServer:
            pass

        ng_base.BaseResourcesServerConfig = _BaseResourcesServerConfig
        ng_base.BaseSeedSessionRequest = _BaseSeedSessionRequest
        ng_base.BaseSeedSessionResponse = _BaseSeedSessionResponse
        ng_base.BaseVerifyRequest = _BaseVerifyRequest
        ng_base.BaseVerifyResponse = _BaseVerifyResponse
        ng_base.SimpleResourcesServer = _SimpleResourcesServer
        ng_utils.SESSION_ID_KEY = "__nemo_gym_session_id"

        sys.modules["nemo_gym"] = ng_pkg
        sys.modules["nemo_gym.base_resources_server"] = ng_base
        sys.modules["nemo_gym.server_utils"] = ng_utils
        injected_names.extend(
            ["nemo_gym", "nemo_gym.base_resources_server", "nemo_gym.server_utils"]
        )

    mod_name = "_aevom_wrapper_app_test"
    spec = importlib.util.spec_from_file_location(mod_name, str(app_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        # Restore api.redis globals immediately so sibling tests are untouched
        if existing_api_redis is not None:
            existing_api_redis.get_redis = saved_get_redis  # type: ignore[attr-defined]
            existing_api_redis._redis_pool = saved_redis_pool  # type: ignore[attr-defined]
        for name in injected_names:
            sys.modules.pop(name, None)

    return mod


@pytest.fixture(scope="module")
def wrapper_mod():
    return _load_wrapper_module_with_stub()


def _make_bare_server(wrapper_mod, tmp_path):
    cls = wrapper_mod.AevomResourcesServer
    server = cls.__new__(cls)
    server.config = wrapper_mod.AevomResourcesServerConfig(
        name="aevom",
        judge_enabled=False,
        sandbox_callback_host="127.0.0.1",
        sandbox_callback_port=18999,
        trace_log_dir=str(tmp_path / "traces"),
        enable_vina_cache=True,
    )
    server._sessions = {}
    server._env_to_session = {}
    server._sandbox_mgr = None
    server._sandbox_callback_url = "http://127.0.0.1:18999"
    server._registry = MagicMock()
    server._judge = None
    server._rewards_config = cls._load_rewards_config()
    server._telemetry_config = MagicMock(enabled=False)
    server._episode_counter = 0
    server._dataset_base_path = None
    server._trace_dir = tmp_path / "traces"
    server._trace_dir.mkdir(parents=True, exist_ok=True)
    server._write_episode_trace = MagicMock()
    server._annotation_tasks = set()
    server._annotation_semaphore = None
    server._bg_executor = None
    server._last_span_flush_ts = 0.0
    server._span_flush_in_flight = False
    return server


@pytest.mark.asyncio
async def test_verify_cleans_up_cookie_session_and_resolves_env_id(
    wrapper_mod, tmp_path, monkeypatch
):
    """Regression for AttributeError('SessionState' has no attribute 'session_id') + session leak."""
    server = _make_bare_server(wrapper_mod, tmp_path)
    flush_mock = MagicMock()
    monkeypatch.setattr(wrapper_mod, "flush_spans", flush_mock)

    req = MagicMock()
    req.session = {"__nemo_gym_session_id": "sess_cookie_42"}

    seed_body = wrapper_mod.AevomSeedSessionRequest(
        preload_refs={},
        ground_truth={"sabotage_type": "loss_of_hbond"},
    )
    seed_resp = await server.seed_session(req, seed_body)
    env_id = seed_resp.env_id
    assert env_id.startswith("env_")
    session = server._sessions["sess_cookie_42"]
    assert session.session_id == "sess_cookie_42"
    assert server._env_to_session[env_id] == "sess_cookie_42"
    # Record one tool call so Tier 2 is ungated
    session.tool_calls.append(
        {"tool_name": "vina_dock", "arguments": {}, "output": "-8.5 kcal/mol", "success": True}
    )

    # NeMo-Gym /verify omits env_id in request body; session is resolved via cookie
    verify_body = wrapper_mod.AevomVerifyRequest.model_validate(
        {
            "responses_create_params": {"input": [{"role": "user", "content": "Go"}]},
            "response": {
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "The loser lost a key hydrogen bond with the hinge.",
                            }
                        ],
                    }
                ]
            },
        }
    )
    assert verify_body.env_id is None

    resp = await server.verify(verify_body, req)
    assert resp.tier2_differentiation["identified"] is True
    assert resp.reward == pytest.approx(0.04 + 0.50)

    # Both session maps must be cleanly popped — no leak, no AttributeError
    assert "sess_cookie_42" not in server._sessions
    assert env_id not in server._env_to_session

    # Trace file records the resolved env_id rather than ""
    assert server._write_episode_trace.call_args.kwargs["env_id"] == env_id
    # flush_spans is NEVER invoked synchronously on the event loop inside verify()
    flush_mock.assert_not_called()


@pytest.mark.asyncio
async def test_schedule_reward_annotation_runs_flush_and_annotate_off_event_loop(
    wrapper_mod, tmp_path, monkeypatch
):
    """Phoenix span flush + reward annotation must execute on the dedicated bg executor."""
    server = _make_bare_server(wrapper_mod, tmp_path)
    event_loop_tid = threading.get_ident()
    flush_tids: list[int] = []
    annotate_tids: list[int] = []
    done = asyncio.Event()
    loop = asyncio.get_running_loop()

    def spy_flush():
        flush_tids.append(threading.get_ident())

    monkeypatch.setattr(wrapper_mod, "flush_spans", spy_flush)

    span = MagicMock()

    def spy_annotate(annotations, phoenix_url=""):
        annotate_tids.append(threading.get_ident())
        loop.call_soon_threadsafe(done.set)

    span.annotate_rewards.side_effect = spy_annotate
    server._telemetry_config = MagicMock(
        enabled=True, phoenix_url="http://127.0.0.1:6006"
    )

    server._schedule_reward_annotation(span, [{"name": "reward.total", "score": 0.5}])
    await asyncio.wait_for(done.wait(), timeout=5.0)
    # Give task cleanup callback a tick to run
    await asyncio.sleep(0.05)

    assert len(flush_tids) == 1
    assert len(annotate_tids) == 1
    assert flush_tids[0] != event_loop_tid
    assert annotate_tids[0] != event_loop_tid
    if server._bg_executor is not None:
        server._bg_executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_execute_tool_vina_dock_missing_receptor_skips_cache_fast_path(
    wrapper_mod, tmp_path, monkeypatch
):
    """Missing receptor_pdb_ref must bypass the vina cache and fall through to VinaDockTool."""
    from api.tools.base import ToolResult
    from api.training.vina_cache import VinaCacheEntry

    server = _make_bare_server(wrapper_mod, tmp_path)
    req = MagicMock()
    req.session = {"__nemo_gym_session_id": "sess_vina_miss"}
    req.headers = {}
    req.json = AsyncMock(return_value={"ligand_sdf_ref": "sdf_winner00"})

    seed_body = wrapper_mod.AevomSeedSessionRequest(
        preload_refs={},
        ground_truth={},
    )
    await server.seed_session(req, seed_body)
    session = server._sessions["sess_vina_miss"]
    session.vina_cache["sdf_winner00"] = VinaCacheEntry(
        cached_affinity=-9.0,
        docked_pdbqt_path=tmp_path / "winner.pdbqt",
        source_sdf_path=tmp_path / "winner.sdf",
    )

    cache_spy = AsyncMock()
    monkeypatch.setattr(wrapper_mod, "build_cached_vina_result", cache_spy)

    server._registry.execute = AsyncMock(
        return_value=ToolResult.error(
            "Both receptor_pdb_ref and ligand_sdf_ref are required"
        )
    )

    resp = await server.execute_tool(tool_name="vina_dock", request=req)
    body_text = resp.body.decode("utf-8")
    assert "receptor_pdb_ref" in body_text
    cache_spy.assert_not_called()
    server._registry.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_verify_gates_no_visible_response_and_skips_judge(
    wrapper_mod, tmp_path, monkeypatch
):
    """Reasoning-only truncated episodes (no_response) must get 0.0 reward and skip judge."""
    server = _make_bare_server(wrapper_mod, tmp_path)
    monkeypatch.setattr(wrapper_mod, "flush_spans", MagicMock())
    judge_mock = MagicMock()
    judge_mock.evaluate = AsyncMock(
        return_value={"reward": 0.24, "total_score": 4, "max_score": 5, "is_sound": True, "parse_ok": True}
    )
    server._judge = judge_mock

    req = MagicMock()
    req.session = {"__nemo_gym_session_id": "sess_trunc_1897"}
    await server.seed_session(
        req,
        wrapper_mod.AevomSeedSessionRequest(
            preload_refs={},
            ground_truth={"sabotage_type": "electrostatic_repulsion"},
        ),
    )
    server._sessions["sess_trunc_1897"].tool_calls.append(
        {"tool_name": "vina_dock", "arguments": {}, "output": "-8.5 kcal/mol", "success": True}
    )

    verify_body = wrapper_mod.AevomVerifyRequest.model_validate(
        {
            "responses_create_params": {"input": [{"role": "user", "content": "Go"}]},
            "response": {
                "output": [
                    {
                        "type": "reasoning",
                        "summary": [
                            {
                                "type": "summary_text",
                                "text": "Clearly electrostatic repulsion caused the drop in affinity...",
                            }
                        ],
                    }
                ]
            },
        }
    )

    resp = await server.verify(verify_body, req)
    assert resp.reward == 0.0
    assert resp.tier2_differentiation["identified"] is False
    assert resp.judge_reasoning_reward == 0.0
    judge_mock.evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_verify_skips_rest_annotations_by_default_and_writes_scalar_metrics(
    wrapper_mod, tmp_path, monkeypatch
):
    """By default verify() must not spam Phoenix REST annotations and must write compact scalar metrics."""
    import json

    monkeypatch.delenv("AEVOM_PHOENIX_REST_ANNOTATIONS", raising=False)
    monkeypatch.setenv("AEVOM_EPISODE_TRACE_DIR", str(tmp_path / "ep_traces"))
    monkeypatch.setenv("AEVOM_WRITE_FULL_EPISODE_TRACES", "false")
    monkeypatch.setenv("AEVOM_FULL_TRACE_SAMPLE_RATE", "0.0")

    server = _make_bare_server(wrapper_mod, tmp_path)
    # Restore the real _write_episode_trace on this server instance
    server._write_episode_trace = wrapper_mod.AevomResourcesServer._write_episode_trace.__get__(
        server, wrapper_mod.AevomResourcesServer
    )
    ann_spy = MagicMock()
    server._schedule_reward_annotation = ann_spy

    req = MagicMock()
    req.session = {"__nemo_gym_session_id": "sess_metrics_1"}
    await server.seed_session(
        req,
        wrapper_mod.AevomSeedSessionRequest(
            preload_refs={},
            ground_truth={"sabotage_type": "steric_clash"},
        ),
    )
    server._sessions["sess_metrics_1"].tool_calls.append(
        {"tool_name": "vina_dock", "arguments": {}, "output": "-9.1 kcal/mol", "success": True}
    )

    verify_body = wrapper_mod.AevomVerifyRequest.model_validate(
        {
            "responses_create_params": {"input": [{"role": "user", "content": "Go"}]},
            "response": {
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Steric clash lowers affinity."}],
                    }
                ]
            },
        }
    )
    await server.verify(verify_body, req)

    ann_spy.assert_not_called()
    metrics_path = tmp_path / "ep_traces" / "episodes_metrics.jsonl"
    assert metrics_path.is_file()
    row = json.loads(metrics_path.read_text(encoding="utf-8").strip())
    assert row["sabotage_type"] == "steric_clash"
    assert row["tool_counts"] == {"vina_dock": 1}
    assert row["has_final_response"] is True
    assert not (tmp_path / "ep_traces" / "episodes.jsonl").exists()


