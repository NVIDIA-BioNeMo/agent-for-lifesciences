# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenFold3 preserves predictor identity and returns failures without substitution."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from api.graph.workflows.structure_prediction import (
    STRUCTURE_PREDICTION_SYSTEM,
    WORKFLOW_DESCRIPTION,
)
from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools import boltz2 as boltz2_mod
from api.tools.base import ContentType, ToolResult
from api.tools.openfold import OpenFold3Tool


SAMPLE_MMCIF = """data_model
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 ? 1.000 2.000 3.000 1.00 88.50 1 ALA A N 1
ATOM 2 C CA . ALA A 1 1 ? 2.200 2.500 3.200 1.00 88.50 1 ALA A CA 1
ATOM 3 C C . ALA A 1 1 ? 3.100 1.500 3.800 1.00 88.50 1 ALA A C 1
ATOM 4 O O . ALA A 1 1 ? 2.900 0.300 3.800 1.00 88.50 1 ALA A O 1
#
"""


class TestBoltz2DefaultGuidance:
    def test_prompts_and_structure_prediction_subgraph_default_to_boltz2(self):
        prompts_path = Path(__file__).resolve().parents[4] / "prompts.md"
        if prompts_path.exists():
            prompts_text = prompts_path.read_text()
            assert "**`boltz2` (DEFAULT):**" in prompts_text
            assert "`openfold3` — structure only, ligands by CCD code. The default" not in prompts_text

        assert "Boltz-2 (default)" in WORKFLOW_DESCRIPTION
        assert "boltz2 (DEFAULT)" in STRUCTURE_PREDICTION_SYSTEM


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("failure", [400, 500, 503, "timeout", "connection"])
async def test_openfold_failure_does_not_invoke_boltz(monkeypatch, local, failure):
    from api.nim.overrides import EndpointOverride, clear_session, set_overrides
    from api.tools.base import _session_id_ctx

    monkeypatch.setenv("AEVOM_MSA_DEFAULT", "none")
    # The removed environment switch must not restore the old cascade.
    monkeypatch.setenv("AEVOM_OPENFOLD3_FALLBACK", "true")
    tool = OpenFold3Tool()
    tool._storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    monkeypatch.setattr(tool, "_get_api_key", lambda: "test-key")
    token = _session_id_ctx.set("explicit-openfold-failure")
    if local:
        set_overrides("explicit-openfold-failure", {"openfold3": EndpointOverride(
            "http://local-openfold3:8000/predict", None, "local-openfold3")})

    def handler(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("upstream timed out", request=request)
        if failure == "connection":
            raise httpx.ConnectError("upstream unavailable", request=request)
        return httpx.Response(failure, json={"detail": "upstream rejected request"})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(
        transport=httpx.MockTransport(handler), timeout=kw.get("timeout", 10)))
    called = False
    async def should_not_run(*args, **kwargs):
        nonlocal called
        called = True
        return ToolResult.error("Unexpected Boltz call")
    monkeypatch.setattr(boltz2_mod.Boltz2Tool, "execute", should_not_run)
    try:
        result = await tool.execute({"sequence": "MKTAYIAKQRQISFVK"})
        assert result.content_type == ContentType.ERROR
        assert "OpenFold3 prediction failed" in str(result.data)
        assert "call boltz2 explicitly" in str(result.data)
        assert not called
        assert await tool._storage.list_artifacts() == []
        if isinstance(failure, int):
            assert f"HTTP {failure}" in str(result.data)
    finally:
        clear_session("explicit-openfold-failure")
        _session_id_ctx.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [None, "proxy-key"])
async def test_selected_local_openfold_routes_to_local_with_appropriate_auth(monkeypatch, key):
    from api.nim.overrides import EndpointOverride, clear_session, set_overrides
    from api.tools.base import _session_id_ctx

    monkeypatch.setenv("AEVOM_MSA_DEFAULT", "none")
    tool = OpenFold3Tool()
    tool._storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    token = _session_id_ctx.set("local-route-test")
    set_overrides("local-route-test", {
        "openfold3": EndpointOverride("http://openfold3:8000/biology/openfold/openfold3/predict", key, "local-openfold3"),
    })
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"outputs": [{"structures_with_scores": [{"structure": SAMPLE_MMCIF, "confidence_score": 0.8, "complex_plddt_score": None, "iptm_score": None}]}]})
    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(tool, "_get_api_key", lambda: pytest.fail("local requests must not load hosted credentials"))
    try:
        result = await tool.execute({"sequence": "MKTAYIAKQRQISFVK", "output_format": "cif"})
        assert result.content_type != ContentType.ERROR
        assert "pLDDT score: not available" in result.metadata["message"]
        assert "ipTM score: not available" in result.metadata["message"]
        assert str(requests[0].url) == "http://openfold3:8000/biology/openfold/openfold3/predict"
        assert requests[0].headers.get("Authorization") == (f"Bearer {key}" if key else None)
        assert "NVCF-POLL-SECONDS" not in requests[0].headers
    finally:
        clear_session("local-route-test")
        _session_id_ctx.reset(token)


@pytest.mark.asyncio
async def test_selected_local_openfold_does_not_fallback_to_boltz(monkeypatch):
    from api.nim.overrides import EndpointOverride, clear_session, set_overrides

    monkeypatch.setenv("AEVOM_MSA_DEFAULT", "none")
    tool = OpenFold3Tool()
    tool._storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    tool._session_id = "local-fallback-test"
    set_overrides("local-fallback-test", {
        "openfold3": EndpointOverride("http://openfold3:8000/predict", None, "local-openfold3"),
    })
    transport = httpx.MockTransport(lambda req: httpx.Response(503))
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda **kw: real_client(transport=transport, timeout=kw.get("timeout", 10.0)),
    )
    called = False

    async def should_not_run(*args, **kwargs):
        nonlocal called
        called = True
        return ToolResult.error("unexpected fallback")

    monkeypatch.setattr(boltz2_mod.Boltz2Tool, "execute", should_not_run)
    try:
        result = await tool.execute({"sequence": "MKTAYIAKQRQISFVK"})
        assert result.content_type == ContentType.ERROR
        assert not called
    finally:
        clear_session("local-fallback-test")
        tool._session_id = None


@pytest.mark.asyncio
async def test_manually_registered_local_openfold_does_not_fallback(monkeypatch):
    from api.nim.overrides import EndpointOverride, clear_session, set_overrides
    from api.tools.base import _session_id_ctx
    monkeypatch.setenv("AEVOM_MSA_DEFAULT", "none")
    tool = OpenFold3Tool()
    tool._storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    token = _session_id_ctx.set("manual-local-openfold")
    set_overrides("manual-local-openfold", {
        "openfold3": EndpointOverride("http://local/predict", None, "manual-registration")})
    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(lambda req: httpx.Response(503)), **kw))
    async def should_not_run(*args, **kwargs):
        pytest.fail("Self-hosted OpenFold3 must not silently fall back")
    monkeypatch.setattr(boltz2_mod.Boltz2Tool, "execute", should_not_run)
    try:
        result = await tool.execute({"sequence": "MKTAYIAKQRQISFVK"})
        assert result.content_type == ContentType.ERROR
    finally:
        clear_session("manual-local-openfold")
        _session_id_ctx.reset(token)


@pytest.mark.asyncio
async def test_independent_prediction_has_stored_openfold_provenance(monkeypatch):
    monkeypatch.setenv("AEVOM_MSA_DEFAULT", "none")
    storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    tool = OpenFold3Tool()
    tool._storage = storage

    async def predict(*args, **kwargs):
        return {"outputs": [{"structures_with_scores": [{
            "structure": SAMPLE_MMCIF, "iptm_score": 0.8,
        }]}]}

    monkeypatch.setattr(tool, "_call_nvidia_api", predict)
    result = await tool.execute({"sequence": "A", "output_format": "cif"})
    assert result.content_type != ContentType.ERROR
    _, metadata = await storage.retrieve_with_metadata(result.data)
    assert metadata["source"] == "openfold3"
    assert metadata["iptm_score"] == 0.8
    assert not metadata.get("fallback_from")
    assert "allow_fallback" not in tool.get_schema()["function"]["parameters"]["properties"]
