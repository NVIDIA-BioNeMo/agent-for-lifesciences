# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attribution, untrusted annotations and capability/runtime eligibility."""
import json

import httpx
import pytest

from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools.base import ContentType
from api.tools.registry import ToolRegistry
from api.tools.uniprot import UniProtFetchSequenceTool
from api.tools.rcsb import FetchAndCleanPdbTool
from api.tools.selection_tools import SelectResiduesTool


@pytest.mark.asyncio
@pytest.mark.parametrize("include", [False, True])
async def test_uniprot_keeps_source_identity_and_optional_untrusted_annotations(monkeypatch, include):
    requests = []
    entry = {"primaryAccession": "P12345", "sequence": {"value": "ACDE", "length": 4, "molWeight": 450},
        "organism": {"taxonId": 9606}, "features": [{"type": "Domain", "description": "Source annotation"}],
        "references": [{"citation": {"id": "123", "title": "Example publication"}}]}
    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"results": [entry]})
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(respond), **kw))
    storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    registry = ToolRegistry()
    registry.register(UniProtFetchSequenceTool())
    result = await registry.execute("fetch_protein_sequence", {"gene_name": "TEST", "include_annotations": include}, storage, session_id="current")
    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    content, meta = await storage.retrieve_with_metadata(result.data)
    assert content == b"ACDE" and meta["scope"] == "canonical"
    assert meta["source_url"] == "https://www.uniprot.org/uniprotkb/P12345/entry"
    assert meta["primary_accession"] == "P12345" and meta["organism_id"] == "9606"
    if include:
        annotations, provenance = await storage.retrieve_with_metadata(meta["annotations_ref"])
        evidence = json.loads(annotations)
        assert evidence["references"] == entry["references"]
        assert evidence["features"] == entry["features"]
        assert "untrusted" in evidence["interpretation"]
        assert provenance["session_id"] == "current"
        assert "fields" not in requests[0].url.params
    else:
        assert "annotations_ref" not in meta
        assert requests[0].url.params["fields"] == "accession,sequence"
        assert len(await storage.list_artifacts()) == 1


def test_only_local_computation_is_offline_eligible():
    assert FetchAndCleanPdbTool().runtime_meta.requires_external_egress
    assert UniProtFetchSequenceTool().runtime_meta.requires_external_egress
    assert not SelectResiduesTool().runtime_meta.requires_external_egress
