# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Phase 4 ESP-Sim and open chemical space backend tools (zero Enamine policy)."""

from __future__ import annotations

from typing import Any

import pytest

from api.tools.chemspace_federated import (
    EspsimScoreTool,
    SearchLocalChemspaceTool,
    SearchZincPubchemTool,
    _is_excluded_vendor,
)


class _FakeStorage:
    def __init__(self) -> None:
        self._items: dict[str, bytes] = {}
        self._n = 0

    async def store(self, data_type: str, content: bytes | str, metadata: dict | None = None, **kwargs) -> str:
        self._n += 1
        ref = f"{data_type}_{self._n:08x}"
        self._items[ref] = content if isinstance(content, bytes) else content.encode("utf-8")
        return ref

    async def retrieve(self, ref: str) -> bytes:
        return self._items[ref]


def test_enamine_exclusion_filter():
    assert _is_excluded_vendor("Enamine REAL Space")
    assert _is_excluded_vendor("enamine_in_stock")
    assert _is_excluded_vendor("REAL-Space 2025")
    assert not _is_excluded_vendor("ZINC22_InStock")
    assert not _is_excluded_vendor("PubChem_Open_Vendors")
    assert not _is_excluded_vendor("MolPort")


@pytest.mark.asyncio
async def test_espsim_score_tool_ranks_and_stores_aligned_sdf():
    storage = _FakeStorage()
    tool = EspsimScoreTool()
    tool.set_storage(storage)

    async def _fake_post(payload: dict[str, Any]) -> dict[str, Any]:
        assert payload["metric"] == "carbo"
        assert len(payload["candidates"]) == 2
        return {
            "success": True,
            "reference_smiles": "c1ccccc1C(=O)O",
            "reference_charge_method": "mmff94",
            "metric": "carbo",
            "align": "crippen",
            "weights": {"shape": 0.5, "esp": 0.5},
            "results": [
                {
                    "id": "tetrazole_isostere",
                    "smiles": "c1ccccc1c2nnn[nH]2",
                    "shape_sim": 0.86,
                    "esp_sim": 0.91,
                    "combined_sim": 0.885,
                    "charge_method": "mmff94",
                    "best_conformer": 0,
                    "aligned_sdf": "tetrazole\n  RDKit\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n",
                },
                {
                    "id": "decoy",
                    "smiles": "CCCCCC",
                    "shape_sim": 0.40,
                    "esp_sim": 0.05,
                    "combined_sim": 0.225,
                    "charge_method": "mmff94",
                    "best_conformer": 0,
                    "aligned_sdf": "decoy\n  RDKit\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n",
                },
            ],
            "errors": [],
        }

    tool._post_espsim = _fake_post  # type: ignore[method-assign]
    res = await tool.execute(
        {
            "reference_smiles": "c1ccccc1C(=O)O",
            "candidate_smiles": ["c1ccccc1c2nnn[nH]2", "CCCCCC"],
        }
    )
    assert res.content_type.value == "text"
    assert "tetrazole_isostere" in res.data
    assert res.metadata["aligned_sdf_ref"].startswith("sdf_")
    assert res.metadata["report_ref"].startswith("json_")


@pytest.mark.asyncio
async def test_search_zinc_pubchem_filters_enamine_and_deduplicates():
    storage = _FakeStorage()
    tool = SearchZincPubchemTool()
    tool.set_storage(storage)

    async def _fake_pubchem(client, smiles, mode, threshold, max_hits, vendors_only):
        return [
            {"id": "CID_2244", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "source": "pubchem", "catalog": "PubChem_Open_Vendors", "mw": 180.16},
            {"id": "CID_9999", "smiles": "CC(=O)Oc1ccccc1C(=O)N", "source": "pubchem", "catalog": "Enamine REAL", "mw": 179.17},
        ]

    async def _fake_zinc22(client, smiles, max_hits):
        return [
            {"id": "ZINC000001", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "source": "zinc22", "catalog": "ZINC22_InStock", "mw": 180.16},
            {"id": "ZINC000002", "smiles": "COc1ccccc1C(=O)O", "source": "zinc22", "catalog": "MolPort", "mw": 152.15},
        ]

    tool._query_pubchem = _fake_pubchem  # type: ignore[method-assign]
    tool._query_zinc22 = _fake_zinc22  # type: ignore[method-assign]

    res = await tool.execute({"query_smiles": "CC(=O)Oc1ccccc1C(=O)O", "sources": ["pubchem", "zinc22"]})
    assert res.content_type.value == "text"
    hits = res.metadata["hits"]
    # Enamine entry excluded; duplicate aspirin SMILES deduplicated -> 2 unique open hits
    assert len(hits) == 2
    assert all("enamine" not in h["catalog"].lower() for h in hits)
    assert res.metadata["csv_ref"].startswith("csv_")


@pytest.mark.asyncio
async def test_search_local_chemspace_stores_csv():
    storage = _FakeStorage()
    tool = SearchLocalChemspaceTool()
    tool.set_storage(storage)

    async def _fake_search(payload: dict[str, Any]) -> dict[str, Any]:
        assert payload["mode"] == "shape_3d"
        return {
            "success": True,
            "mode": "shape_3d",
            "num_hits": 1,
            "hits": [{"id": "OPEN_1", "smiles": "c1ccccc1O", "catalog": "open_zinc", "license": "open", "mw": 94.11, "usrcat_sim": 0.92}],
        }

    tool._post_search = _fake_search  # type: ignore[method-assign]
    res = await tool.execute({"query": "c1ccccc1O", "mode": "shape_3d"})
    assert res.content_type.value == "text"
    assert "OPEN_1" in res.data
    assert res.metadata["csv_ref"].startswith("csv_")


def test_dynamic_catalog_pickers_exclude_enamine_and_real():
    from api.tools.chemspace_federated import _pick_arthor_table, _pick_smallworld_map

    sw_maps = {
        "REAL-Database-25Q2.smi.anon": {
            "name": "Enamine-REAL-25Q2-48B",
            "enabled": True,
            "status": "Available",
            "numEntries": 48_000_000_000,
        },
        "in-stock-25Q2.smi.anon": {
            "name": "In-Stock-25Q2-11M",
            "enabled": True,
            "status": "Available",
            "numEntries": 11_300_000,
        },
        "zinc20-forsale-25Q2.smi.anon": {
            "name": "ZINC20-ForSale-25Q2-1.9B",
            "enabled": True,
            "status": "Available",
            "numEntries": 1_900_000_000,
        },
    }
    assert _pick_smallworld_map(sw_maps) == "in-stock-25Q2.smi.anon"

    arthor_tables = [
        {"displayName": "Enamine-REAL-25Q1", "idxTypes": ["SIM", "SUB"], "priority": 1},
        {"displayName": "In-Stock-19Q4-14.1M", "idxTypes": ["SIM", "SUB"], "priority": 4},
        {"displayName": "ZINC20-ForSale-22Q1", "idxTypes": ["SIM", "SUB"], "priority": 13},
    ]
    assert _pick_arthor_table(arthor_tables, "SIM") == "In-Stock-19Q4-14.1M"
    assert _pick_arthor_table(arthor_tables, "SUB") == "In-Stock-19Q4-14.1M"


@pytest.mark.asyncio
async def test_federated_search_surfaces_http_errors_loudly_and_parses_arthor_columns(monkeypatch):
    import httpx
    import api.tools.chemspace_federated as cf

    cf._SW_MAP_CACHE = (0.0, None)
    cf._ARTHOR_TABLE_CACHE.clear()

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith("https://sw.docking.org/search/maps"):
            return httpx.Response(
                200,
                json={
                    "in-stock-25Q2.smi.anon": {
                        "name": "In-Stock-25Q2-11M",
                        "enabled": True,
                        "status": "Available",
                        "numEntries": 11_000_000,
                    }
                },
            )
        if url.startswith("https://sw.docking.org/search/view"):
            return httpx.Response(503, text="Backend overloaded")
        if url.startswith("https://arthor.docking.org/dt/data"):
            return httpx.Response(
                200,
                json=[{"displayName": "In-Stock-19Q4-14.1M", "idxTypes": ["SIM", "SUB"], "priority": 4}],
            )
        if "/dt/In-Stock-19Q4-14.1M/search" in url:
            return httpx.Response(
                200,
                json={
                    "header": ["arthor.rank", "arthor.index", "SMILES", "Identifier", "arthor.source", "arthor.score"],
                    "data": [
                        [1, 100, "CC(=O)Oc1ccccc1C(=O)O", "ZINC000000000053", "In-Stock-19Q4-14.1M", "1.000"],
                        [2, 200, "CCCC", "ENAMINE_999", "Enamine_REAL", "0.950"],
                    ],
                },
            )
        return httpx.Response(404, text="not found")

    transport = httpx.MockTransport(_handler)
    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        cf.httpx,
        "AsyncClient",
        lambda *a, **kw: orig_client(transport=transport, **{k: v for k, v in kw.items() if k != "transport"}),
    )

    tool = SearchZincPubchemTool()
    res = await tool.execute(
        {
            "query_smiles": "CC(=O)Oc1ccccc1C(=O)O",
            "sources": ["smallworld", "arthor"],
            "max_hits": 10,
        }
    )
    assert res.content_type.value == "text"
    # SmallWorld 503 must be surfaced as an explicit error, NOT silent "0 hit(s)"
    assert "error" in res.metadata["source_status"]["smallworld"].lower()
    assert "503" in res.metadata["source_status"]["smallworld"]
    # Arthor parses real SMILES + ZINC ID columns and filters out Enamine row
    hits = res.metadata["hits"]
    assert len(hits) == 1
    assert hits[0]["id"] == "ZINC000000000053"
    assert hits[0]["smiles"] == "CC(=O)Oc1ccccc1C(=O)O"
