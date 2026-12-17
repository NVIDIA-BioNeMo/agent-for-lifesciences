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

"""Production-side validation tests for the structure_query graph wrapper.

The graph tool wrapper must reject ``structure_query`` calls whose
``pdb_ref`` argument does not correspond to a structure currently
loaded in the viewer. This guards against the agent's ref drifting
from what the user actually sees in Molstar.
"""

import asyncio
import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

# Pre-stub api.redis and api.pending_ops to avoid `api/` ending up on
# sys.path and shadowing the installed `redis` package while running
# the test under pytest. The wrapper imports these lazily inside the
# STRUCTURE_QUERY branch and never actually touches them on the
# rejection path we are exercising.
if "api.redis" not in sys.modules:
    fake_redis_mod = types.ModuleType("api.redis")
    fake_redis_mod.get_redis = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]
    sys.modules["api.redis"] = fake_redis_mod
if "api.pending_ops" not in sys.modules:
    fake_pending_mod = types.ModuleType("api.pending_ops")

    class _FakePending:
        def __init__(self, *_args, **_kwargs):
            pass

        async def register(self, *_args, **_kwargs):
            return None

    fake_pending_mod.RedisPendingOps = _FakePending  # type: ignore[attr-defined]
    sys.modules["api.pending_ops"] = fake_pending_mod

from api.graph.tools import (  # noqa: E402
    _graph_request_id_ctx,
    _graph_session_id_ctx,
    _graph_storage_ctx,
    _make_tool_wrapper,
    _viz_event_queue,
)
from api.tools.base import ContentType, ToolResult  # noqa: E402
from api.tools.viewer_state import StructureInfo, ViewerState  # noqa: E402


_STRUCTURE_QUERY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "structure_query",
        "description": "test",
        "parameters": {
            "type": "object",
            "properties": {
                "pdb_ref": {"type": "string"},
                "molql": {"type": "string"},
            },
            "required": ["pdb_ref", "molql"],
        },
    },
}


@pytest.fixture
def viz_queue():
    return asyncio.Queue()


@pytest.fixture
def ctx_tokens(viz_queue):
    tokens = [
        _graph_storage_ctx.set(MagicMock()),
        _graph_session_id_ctx.set("sess_test"),
        _graph_request_id_ctx.set("req_test"),
        _viz_event_queue.set(viz_queue),
    ]
    yield
    for token, var in zip(reversed(tokens), [
        _viz_event_queue,
        _graph_request_id_ctx,
        _graph_session_id_ctx,
        _graph_storage_ctx,
    ]):
        var.reset(token)


def _patched_registry(monkeypatch, fake_registry):
    import api.tools.registry as registry_mod
    monkeypatch.setattr(registry_mod, "get_registry", lambda: fake_registry)


def _patched_viewer(monkeypatch, fake_viewer):
    import api.tools.viewer_state as vs_mod
    monkeypatch.setattr(
        vs_mod, "get_current_viewer_state", AsyncMock(return_value=fake_viewer)
    )


@pytest.mark.asyncio
async def test_validation_blocks_unloaded_pdb_ref(
    ctx_tokens, viz_queue, monkeypatch
):
    """Wrapper should error when pdb_ref isn't in viewer_state.structures."""
    sq_result = ToolResult(
        content_type=ContentType.STRUCTURE_QUERY,
        data={
            "pdb_ref": "pdb_unloaded",
            "molql": "(sel.atom.atoms)",
            "action": "select",
        },
        metadata={},
    )
    fake_viewer = ViewerState(
        is_empty=False,
        structures=[StructureInfo(label="loaded", pdb_ref="pdb_loaded")],
    )

    fake_registry = MagicMock()
    fake_registry.execute = AsyncMock(return_value=sq_result)
    _patched_registry(monkeypatch, fake_registry)
    _patched_viewer(monkeypatch, fake_viewer)

    wrapper = _make_tool_wrapper("structure_query", _STRUCTURE_QUERY_SCHEMA)
    out = await wrapper.coroutine(pdb_ref="pdb_unloaded", molql="(sel.atom.atoms)")

    assert "pdb_unloaded" in out
    assert "not loaded" in out.lower() or "visualize_pdb" in out
    assert viz_queue.empty(), "validation must short-circuit before queuing viz"


@pytest.mark.asyncio
async def test_validation_passes_when_pdb_ref_loaded(
    ctx_tokens, viz_queue, monkeypatch
):
    """Wrapper should queue the viz event when pdb_ref is loaded."""
    sq_result = ToolResult(
        content_type=ContentType.STRUCTURE_QUERY,
        data={"pdb_ref": "pdb_loaded", "molql": "(x)", "action": "select"},
        metadata={},
    )
    fake_viewer = ViewerState(
        is_empty=False,
        structures=[StructureInfo(label="loaded", pdb_ref="pdb_loaded")],
    )

    fake_registry = MagicMock()
    fake_registry.execute = AsyncMock(return_value=sq_result)
    _patched_registry(monkeypatch, fake_registry)
    _patched_viewer(monkeypatch, fake_viewer)

    wrapper = _make_tool_wrapper("structure_query", _STRUCTURE_QUERY_SCHEMA)
    await wrapper.coroutine(pdb_ref="pdb_loaded", molql="(x)")

    assert not viz_queue.empty(), "valid pdb_ref should queue a viz event"
    event = await viz_queue.get()
    assert event["tool_event"]["type"] == "structure_query"


_ALIGN_SCHEMA = {
    "type": "function",
    "function": {
        "name": "align_to_reference",
        "description": "test",
        "parameters": {
            "type": "object",
            "properties": {
                "candidate_ref": {"type": "string"},
                "reference_ref": {"type": "string"},
            },
            "required": ["candidate_ref", "reference_ref"],
        },
    },
}


def _patched_viewer_state_write(monkeypatch):
    """Stub the viewer-state record, which needs Redis and is not under test."""
    import api.tools.viewer_state as vs_mod

    monkeypatch.setattr(vs_mod, "add_visualization_to_state", AsyncMock())


def _align_result(roles=None) -> ToolResult:
    event = {
        "type": "visualize_pdb",
        "pdb": "ATOM      1  CA  ALA A   1\nEND\n",
        "format": "pdb",
        "label": "candidate on reference",
    }
    if roles is not None:
        event["roles"] = roles
    return ToolResult(
        content_type=ContentType.DATA_REFERENCE,
        data="pdb_overlay",
        metadata={"message": "aligned", "visualization_events": [event]},
    )


@pytest.mark.asyncio
async def test_roles_reach_the_viewer_from_a_visualization_event(
    ctx_tokens, viz_queue, monkeypatch
):
    """A tool-emitted overlay must be able to colour its chains apart.

    The PDB_3D branch has always passed `roles` through. The
    `visualization_events` branch did not, so `align_to_reference` -- whose
    whole output is two ligands in one pocket -- would have rendered both in
    one colour, which is the one thing that overlay exists not to do.
    """
    roles = {"target": ["A", "R"], "binder": ["L"]}
    fake_registry = MagicMock()
    fake_registry.execute = AsyncMock(return_value=_align_result(roles))
    _patched_registry(monkeypatch, fake_registry)
    _patched_viewer_state_write(monkeypatch)

    wrapper = _make_tool_wrapper("align_to_reference", _ALIGN_SCHEMA)
    await wrapper.coroutine(candidate_ref="pdb_a", reference_ref="pdb_b")

    event = (await viz_queue.get())["tool_event"]
    assert event["type"] == "visualize_pdb"
    assert event["roles"] == roles


@pytest.mark.asyncio
async def test_an_event_without_roles_is_still_queued(
    ctx_tokens, viz_queue, monkeypatch
):
    """Every other tool emitting one of these sends no roles; keep it working."""
    fake_registry = MagicMock()
    fake_registry.execute = AsyncMock(return_value=_align_result())
    _patched_registry(monkeypatch, fake_registry)
    _patched_viewer_state_write(monkeypatch)

    wrapper = _make_tool_wrapper("align_to_reference", _ALIGN_SCHEMA)
    await wrapper.coroutine(candidate_ref="pdb_a", reference_ref="pdb_b")

    event = (await viz_queue.get())["tool_event"]
    assert "roles" not in event


@pytest.mark.asyncio
async def test_validation_skipped_when_viewer_has_no_known_refs(
    ctx_tokens, viz_queue, monkeypatch
):
    """If no structures advertise pdb_ref (e.g. legacy state), don't block."""
    sq_result = ToolResult(
        content_type=ContentType.STRUCTURE_QUERY,
        data={"pdb_ref": "pdb_anything", "molql": "(x)", "action": "select"},
        metadata={},
    )
    fake_viewer = ViewerState(
        is_empty=False,
        structures=[StructureInfo(label="legacy", pdb_ref="")],
    )

    fake_registry = MagicMock()
    fake_registry.execute = AsyncMock(return_value=sq_result)
    _patched_registry(monkeypatch, fake_registry)
    _patched_viewer(monkeypatch, fake_viewer)

    wrapper = _make_tool_wrapper("structure_query", _STRUCTURE_QUERY_SCHEMA)
    await wrapper.coroutine(pdb_ref="pdb_anything", molql="(x)")

    assert not viz_queue.empty()


def _job_status_result(job_id="job-1", mode="live") -> ToolResult:
    return ToolResult.text("MDeq job job-1: running.", metadata={
        "job_id": job_id, "status": "running",
        "visualization_events": [{"type": "visualize_trajectory", "job_id": job_id, "mode": mode}],
    })


_JOB_STATUS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "job_status",
        "description": "test",
        "parameters": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}, "show": {"type": "string"}},
            "required": ["job_id"],
        },
    },
}


@pytest.mark.asyncio
async def test_a_trajectory_event_for_this_sessions_job_reaches_the_viewer(
    ctx_tokens, viz_queue, monkeypatch
):
    import api.graph.tools as graph_tools

    seen = []

    async def owned(job_id, session_id):
        seen.append((job_id, session_id))
        return True

    monkeypatch.setattr(graph_tools, "_job_in_session", owned)
    fake_registry = MagicMock()
    fake_registry.execute = AsyncMock(return_value=_job_status_result())
    _patched_registry(monkeypatch, fake_registry)

    wrapper = _make_tool_wrapper("job_status", _JOB_STATUS_SCHEMA)
    await wrapper.coroutine(job_id="job-1", show="live")

    event = (await viz_queue.get())["tool_event"]
    assert event == {"type": "visualize_trajectory", "job_id": "job-1", "mode": "live"}
    assert seen == [("job-1", "sess_test")]


@pytest.mark.asyncio
async def test_a_trajectory_event_for_another_sessions_job_is_dropped(
    ctx_tokens, viz_queue, monkeypatch
):
    import api.graph.tools as graph_tools

    monkeypatch.setattr(graph_tools, "_job_in_session", AsyncMock(return_value=False))
    fake_registry = MagicMock()
    fake_registry.execute = AsyncMock(return_value=_job_status_result())
    _patched_registry(monkeypatch, fake_registry)

    wrapper = _make_tool_wrapper("job_status", _JOB_STATUS_SCHEMA)
    await wrapper.coroutine(job_id="job-1", show="live")

    assert viz_queue.empty()


_DOWNLOAD_SCHEMA = {
    "type": "function",
    "function": {
        "name": "download_to_browser",
        "description": "test",
        "parameters": {
            "type": "object",
            "properties": {
                "artifact_ref": {"type": "string"},
                "filename": {"type": "string"},
            },
            "required": ["artifact_ref"],
        },
    },
}


@pytest.mark.asyncio
async def test_a_download_event_reaches_the_browser_with_its_session(
    ctx_tokens, viz_queue, monkeypatch
):
    """The browser builds the download URL from this session, so it must ride along."""
    result = ToolResult.text(
        "sent",
        metadata={
            "visualization_events": [
                {
                    "type": "download_artifact",
                    "reference": "sdf_ab12cd34:2",
                    "filename": "best_sdf_ab12cd34_2.sdf",
                    "stem": "best",
                }
            ]
        },
    )
    fake_registry = MagicMock()
    fake_registry.execute = AsyncMock(return_value=result)
    _patched_registry(monkeypatch, fake_registry)

    wrapper = _make_tool_wrapper("download_to_browser", _DOWNLOAD_SCHEMA)
    await wrapper.coroutine(artifact_ref="sdf_ab12cd34:2", filename="best")

    event = (await viz_queue.get())["tool_event"]
    assert event == {
        "type": "download_artifact",
        "reference": "sdf_ab12cd34:2",
        "filename": "best_sdf_ab12cd34_2.sdf",
        "session_id": "sess_test",
        "stem": "best",
    }


_PHARMACOPHORE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "visualize_pharmacophore",
        "description": "test",
        "parameters": {
            "type": "object",
            "properties": {"model_ref": {"type": "string"}},
            "required": ["model_ref"],
        },
    },
}


@pytest.mark.asyncio
async def test_a_pharmacophore_scene_reaches_the_viewer_whole(
    ctx_tokens, viz_queue, monkeypatch
):
    """The scene is the frontend's whole input, so it passes through untouched,
    and the viewer state records the receptor so structure_query can find it."""
    import api.tools.viewer_state as vs_mod

    scene = {
        "type": "visualize_pharmacophore",
        "label": "Pharmacophore: pdb_r",
        "model_ref": "pharmacophore_ab12",
        "receptor": {"pdb": "ATOM      1  CA  ALA A   1\nEND\n", "format": "pdb",
                     "ref": "pdb_r", "chain": "A"},
        "features": [{"index": 0, "family": "donor", "role": "model",
                      "position": [0.0, 0.0, 0.0], "radius_a": 1.2, "residues": []}],
        "excluded_volumes": [],
        "ligands": [{"ref": "sdf_p:3"}],
    }
    record = AsyncMock()
    monkeypatch.setattr(vs_mod, "add_visualization_to_state", record)
    fake_registry = MagicMock()
    fake_registry.execute = AsyncMock(
        return_value=ToolResult.text("shown", metadata={"visualization_events": [scene]})
    )
    _patched_registry(monkeypatch, fake_registry)

    wrapper = _make_tool_wrapper("visualize_pharmacophore", _PHARMACOPHORE_SCHEMA)
    await wrapper.coroutine(model_ref="pharmacophore_ab12")

    event = (await viz_queue.get())["tool_event"]
    assert event == scene
    kwargs = record.await_args.kwargs
    assert kwargs["pdb_ref"] == "pdb_r"
    assert kwargs["structure_type"] == "complex"
    assert kwargs["metadata"]["ligands"] == ["sdf_p:3"]
