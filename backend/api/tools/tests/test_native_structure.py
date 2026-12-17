# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native bytes, exact construct mapping, bounded HTTP and session isolation."""
import json

import httpx
import pytest

from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.tools.base import ContentType
from api.tools.rcsb import FetchAndCleanPdbTool
from api.tools.registry import ToolRegistry
from api.tools.structure_mapping import observed_chain

def chain_cif(*, labels=(7, 8, 9), author=(50, 50, 90), insertions=("?", "A", "?"),
              comps=("GLY", "SER", "VAL"), chain="Target42", label_chain="XA", broken=False, missing_ca=False, sidechains=False):
    header = f"""data_test
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
#
loop_
_struct_asym.id
_struct_asym.entity_id
{label_chain} 1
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
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
"""
    rows = []
    for i, (label, number, insertion, comp) in enumerate(zip(labels, author, insertions, comps)):
        for j, atom in enumerate(("N", "CA", "C", "CB") if sidechains else ("N", "CA", "C")):
            if missing_ca and i == 1 and atom == "CA":
                continue
            x = 3 * i + j + (10 if broken and i > 0 else 0)
            y = 2.5 if atom == "CB" else 0
            if atom == "CB":
                x = 3 * i + 1
            rows.append(f"ATOM {len(rows)+1} {atom[0]} {atom} . {comp} {label_chain} 1 {label} {insertion} {x} {y} 0 1.0 80.0 {number} {chain} 1")
    return (header + "\n".join(rows) + "\n#\n").encode()



@pytest.mark.parametrize("changes", [{"labels": (7,9,10)}, {"broken": True}, {"missing_ca": True},
    {"comps": ("GLY", "MSE", "VAL")}, {"labels": (7,7,8)}])
def test_unsafe_constructs_are_not_stitched_or_mutated(changes):
    with pytest.raises(ValueError):
        observed_chain(chain_cif(**changes), "Target42", "")


def test_author_insertions_and_nonunit_label_offset_are_preserved():
    info = observed_chain(chain_cif(), "Target42", "")
    assert info["sequence"] == "GSV"
    assert [(r["auth_seq"], r["ins_code"], r["label_seq"], r["sequence_index"]) for r in info["residue_mapping"]] == [
        (50,"",7,1), (50,"A",8,2), (90,"",9,3)]


@pytest.mark.asyncio
async def test_native_download_preserves_bytes_and_stores_observed_mapping(monkeypatch):
    from api.tools import rcsb
    native = chain_cif()
    requests = []
    def handle(req):
        requests.append(str(req.url))
        return httpx.Response(200, content=native)
    real = httpx.AsyncClient
    monkeypatch.setattr(rcsb.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handle), **kw))
    storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    registry = ToolRegistry()
    registry.register(FetchAndCleanPdbTool())
    args = {"pdb_id": "1abc", "output_mode": "native_mmcif", "target_chain": "Target42"}
    result = await registry.execute("fetch_and_clean_pdb", args, SessionScopedStorage(storage, "current"), session_id="current")
    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    assert requests == ["https://files.rcsb.org/download/1ABC.cif"]
    assert await storage.retrieve(result.data) == native
    assert await storage.retrieve(result.metadata["sequence_ref"]) == b"GSV"
    report = json.loads(await storage.retrieve(result.metadata["mapping_ref"]))
    assert report["residue_mapping"][1]["ins_code"] == "A"
    assert report["source_ref"] == result.data
    before = len(await storage.list_artifacts())
    result2 = await registry.execute("fetch_and_clean_pdb", {"output_mode": "native_mmcif", "structure_ref": result.data, "target_chain": "Target42"}, SessionScopedStorage(storage, "other"), session_id="other")
    assert result2.content_type == ContentType.ERROR
    assert len(await storage.list_artifacts()) == before


@pytest.mark.asyncio
async def test_bad_native_mapping_fails_before_any_artifact_write(monkeypatch):
    native = chain_cif(broken=True)
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=native)), **kw))
    storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    registry = ToolRegistry()
    registry.register(FetchAndCleanPdbTool())
    result = await registry.execute("fetch_and_clean_pdb", {"pdb_id": "1ABC", "output_mode": "native_mmcif", "target_chain": "Target42"}, SessionScopedStorage(storage, "current"), session_id="current")
    assert result.content_type == ContentType.ERROR
    assert await storage.list_artifacts() == []


@pytest.mark.asyncio
async def test_bounded_http_refuses_oversize_or_redirected_sources():
    from api.tools.http_common import bounded_get, HttpToolError
    for response in (httpx.Response(200, content=b"too long"), httpx.Response(302, headers={"Location": "https://elsewhere.test"})):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: response)) as client:
            with pytest.raises(HttpToolError):
                await bounded_get(client, "https://files.rcsb.org/test", max_bytes=3)


@pytest.mark.asyncio
async def test_native_mapping_and_hotspot_selection_compose_without_preparer_metadata(monkeypatch):
    from api.tools.selection_tools import SelectResiduesTool
    from api.tools.design_spec_tools import CreateDesignSpecTool
    from api.tools.rfdiffusion import RFDiffusionTool
    from api.tools import selection_tools
    monkeypatch.setattr(selection_tools, "_get_redis", lambda: None)
    storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    registry = ToolRegistry()
    for tool in (FetchAndCleanPdbTool(), SelectResiduesTool(), CreateDesignSpecTool(), RFDiffusionTool()):
        registry.register(tool)
    native = chain_cif(comps=("ALA",)*3, sidechains=True)
    ref = await storage.store("mmcif", native, {"session_id": "current", "source": "user_upload"})
    mapped = await registry.execute("fetch_and_clean_pdb", {"structure_ref": ref, "output_mode": "native_mmcif", "target_chain": "Target42"}, SessionScopedStorage(storage, "current"), session_id="current")
    assert mapped.content_type == ContentType.DATA_REFERENCE, mapped.data
    args = {"structure_ref": ref, "chain": "Target42", "hotspot_proposal": {
        "sequence_ref": mapped.metadata["sequence_ref"], "numbering": "author", "count": 2,
        "candidates": [{"number": 50, "insertion_code": "A", "amino_acid": "A"}, {"number": 90, "amino_acid": "A"}]}}
    result = await registry.execute("select_residues", args, SessionScopedStorage(storage, "current"), session_id="current")
    assert result.content_type == ContentType.JSON, result.data
    assert result.data["requires_confirmation"] is True
    assert result.data["hotspot_indices"] == [2,3]
    assert result.metadata["visualization_events"]
    selection = json.loads(await storage.retrieve(result.data["selection_ref"]))
    assert len(selection["atoms"]) == 2
    assert {a["residue"]["insCode"] for a in selection["atoms"]} == {"", "A"}
    report = json.loads(await storage.retrieve(result.data["report_ref"]))
    assert report["evidence_claims_independently_verified"] is False
    spec = await registry.execute("create_design_spec", {"target_ref": ref, "hotspot_selection_ref": result.data["selection_ref"], "engine": "rfd4"}, SessionScopedStorage(storage, "current"), session_id="current")
    assert spec.content_type != ContentType.ERROR, spec.data
    # The existing engine-bound spec must reject accidental RFdiffusion use
    # before any inference. The workflow skill supplies this deterministic guard.
    refused = await registry.execute("rfdiffusion_design_backbone", {"design_spec_ref": spec.metadata["design_spec_ref"]}, SessionScopedStorage(storage, "current"), session_id="current")
    assert refused.content_type == ContentType.ERROR
    args["hotspot_proposal"]["candidates"][0]["amino_acid"] = "V"
    refused = await registry.execute("select_residues", args, SessionScopedStorage(storage, "current"), session_id="current")
    assert refused.content_type == ContentType.ERROR
    refused = await registry.execute("select_residues", args, SessionScopedStorage(storage, "other"), session_id="other")
    assert refused.content_type == ContentType.ERROR


def test_provider_schemas_have_no_top_level_union_keywords():
    from api.llm.anthropic_client import to_anthropic_tools
    from api.llm.openai_responses_client import to_responses_tools
    from api.tools.selection_tools import SelectResiduesTool

    schemas = [FetchAndCleanPdbTool().get_schema(), SelectResiduesTool().get_schema()]
    for converted in (to_anthropic_tools(schemas), to_responses_tools(schemas)):
        for tool in converted:
            parameters = tool.get("input_schema", tool.get("parameters"))
            assert parameters["type"] == "object"
            assert not {"anyOf", "oneOf", "allOf"} & parameters.keys()


@pytest.mark.asyncio
async def test_native_download_accepts_uncompressed_cif_larger_than_evidence_cap(monkeypatch):
    from api.tools import rcsb
    from api.tools.http_common import MAX_RESPONSE_BYTES

    native = chain_cif() + b"#" + b"x" * (MAX_RESPONSE_BYTES + 1) + b"\n"
    real = httpx.AsyncClient
    monkeypatch.setattr(rcsb.httpx, "AsyncClient", lambda **kw: real(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=native)), **kw))
    tool = FetchAndCleanPdbTool()
    tool._storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    result = await tool.execute({"pdb_id": "1ABC", "output_mode": "native_mmcif"})
    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    assert await tool._storage.retrieve(result.data) == native


def without_insertion_column(native):
    lines = []
    for line in native.decode().splitlines():
        if line == "_atom_site.pdbx_PDB_ins_code":
            continue
        if line.startswith("ATOM "):
            parts = line.split()
            parts.pop(9)
            line = " ".join(parts)
        lines.append(line)
    return ("\n".join(lines) + "\n").encode()


@pytest.mark.asyncio
@pytest.mark.parametrize("read_shared", [False, True])
async def test_shared_native_and_hotspots_obey_storage_read_policy(monkeypatch, read_shared):
    from api.tools.selection_tools import SelectResiduesTool
    from api.tools import selection_tools
    monkeypatch.setattr(selection_tools, "_get_redis", lambda: None)
    base = DataStorageService(repository=InMemoryDataArtifactRepository())
    native = without_insertion_column(chain_cif(author=(50, 51, 52), insertions=("?",)*3,
        comps=("ALA",)*3, sidechains=True))
    ref = await base.store("mmcif", native, {"session_id": None})
    sequence_ref = await base.store("sequence", b"AAA", {"session_id": None})
    storage = SessionScopedStorage(base, "rollout", read_shared=read_shared)
    registry = ToolRegistry()
    registry.register(FetchAndCleanPdbTool())
    registry.register(SelectResiduesTool())
    mapped = await registry.execute("fetch_and_clean_pdb", {
        "structure_ref": ref, "pdb_id": None, "output_mode": "native_mmcif", "target_chain": "Target42",
        "partner_chain": None, "chains": None, "keep_ligands": None, "assembly_mode": None,
    }, storage, session_id="rollout")
    args = {"structure_ref": ref, "chain": "Target42", "residues": None, "atoms": None,
        "numbering": None, "include_waters": None, "hotspot_proposal": {
            "sequence_ref": sequence_ref, "partner_chain": None, "count": 2}}
    proposed = await registry.execute("select_residues", args, storage, session_id="rollout")
    if not read_shared:
        assert mapped.content_type == proposed.content_type == ContentType.ERROR
        assert len(await base.list_artifacts()) == 2
        return
    assert mapped.content_type == ContentType.DATA_REFERENCE, mapped.data
    assert proposed.content_type == ContentType.JSON, proposed.data
    assert proposed.data["requires_confirmation"]
    assert await base.retrieve(ref) == native
    _, meta = await base.retrieve_with_metadata(proposed.data["selection_ref"])
    assert meta["session_id"] == "rollout"


def test_unrelated_unnumbered_nonpolymer_does_not_reject_native_target():
    native = chain_cif().rstrip(b"#\n") + b"\nHETATM 99 O O . HOH W 2 . ? 20 20 20 1 80 ? W 1\n#\n"
    assert observed_chain(native, "Target42", "")["sequence"] == "GSV"


def test_unreadable_target_atom_is_still_rejected():
    lines = chain_cif(sidechains=True).decode().splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith("ATOM ") and line.split()[3] == "CB")
    parts = lines[index].split()
    parts[15] = "BAD"
    lines[index] = " ".join(parts)
    with pytest.raises(ValueError, match="target atom rows"):
        observed_chain(("\n".join(lines) + "\n").encode(), "Target42", "")


@pytest.mark.asyncio
async def test_hotspot_none_keeps_ordinary_selection_mode(monkeypatch):
    from api.tools.selection_tools import SelectResiduesTool
    from api.tools import selection_tools
    monkeypatch.setattr(selection_tools, "_get_redis", lambda: None)
    base = DataStorageService(repository=InMemoryDataArtifactRepository())
    storage = SessionScopedStorage(base, "current")
    ref = await storage.store("mmcif", chain_cif())
    registry = ToolRegistry()
    registry.register(SelectResiduesTool())
    result = await registry.execute("select_residues", {"structure_ref": ref,
        "chain": "Target42", "residues": [90], "hotspot_proposal": None}, storage, session_id="current")
    assert result.content_type != ContentType.ERROR, result.data


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{}, {"pdb_id": "1ABC", "structure_ref": "mmcif_fake"}])
async def test_native_mode_requires_exactly_one_input_at_runtime(arguments):
    tool = FetchAndCleanPdbTool()
    tool._storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    result = await tool.execute({"output_mode": "native_mmcif", **arguments})
    assert result.content_type == ContentType.ERROR
    assert "exactly one" in str(result.data)
