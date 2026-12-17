# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ChEMBL bioactivity retrieval and reduction (`chembl_search`)."""

from __future__ import annotations

import csv
import io
from typing import Any

import httpx
import pytest

from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools.base import ContentType
from api.tools.chembl import (
    ChEMBLSearchTool,
    parse_activity_row,
    reduce_readings,
    resolve_activity_label,
)


def _mock_transport(routes: dict[str, Any]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        key = request.url.path
        entry = routes.get(key)
        if callable(entry):
            return entry(request)
        if entry is None:
            return httpx.Response(404, json={"detail": f"unmocked {key}"})
        status, payload = entry
        return httpx.Response(status, json=payload)

    return httpx.MockTransport(handler)


@pytest.fixture
def storage() -> DataStorageService:
    return DataStorageService(repository=InMemoryDataArtifactRepository())


class TestReductionInvariants:
    def test_exact_beats_censored_bounds_and_takes_median(self):
        rows = [
            # One exact 10 nM (pAct 8.0), one outlier exact 100 nM (7.0), one exact 25 nM (7.602),
            # plus two censored "> 10000 nM" screens that stopped early.
            {
                "molecule_chembl_id": "CHEMBL1",
                "canonical_smiles": "CCO",
                "standard_type": "IC50",
                "standard_relation": "=",
                "standard_value": "10",
                "standard_units": "nM",
                "assay_chembl_id": "A1",
            },
            {
                "molecule_chembl_id": "CHEMBL1",
                "canonical_smiles": "CCO",
                "standard_type": "IC50",
                "standard_relation": "=",
                "standard_value": "100",
                "standard_units": "nM",
                "assay_chembl_id": "A2",
            },
            {
                "molecule_chembl_id": "CHEMBL1",
                "canonical_smiles": "CCO",
                "standard_type": "IC50",
                "standard_relation": "~",
                "standard_value": "25",
                "standard_units": "nM",
                "assay_chembl_id": "A3",
            },
            {
                "molecule_chembl_id": "CHEMBL1",
                "canonical_smiles": "CCO",
                "standard_type": "IC50",
                "standard_relation": ">",
                "standard_value": "10000",
                "standard_units": "nM",
                "assay_chembl_id": "A4",
            },
            # Flagged validity comment must be dropped even if extreme
            {
                "molecule_chembl_id": "CHEMBL1",
                "canonical_smiles": "CCO",
                "standard_type": "IC50",
                "standard_relation": "=",
                "standard_value": "0.001",
                "standard_units": "nM",
                "data_validity_comment": "Outside typical range",
                "assay_chembl_id": "A5",
            },
        ]
        parsed = [r for row in rows if (r := parse_activity_row(row)) is not None]
        assert len(parsed) == 4  # validity-flagged row dropped
        reduced = reduce_readings(parsed)
        act = reduced[("CHEMBL1", "IC50")]
        assert act.bound == "exact"
        assert act.value == pytest.approx(7.602, abs=1e-3)
        assert act.readings == 4
        assert act.spread == pytest.approx(1.0, abs=1e-3)

    def test_censored_upper_bound_preserves_negative_class_only_when_settled(self):
        # IC50 > 10 uM (pAct <= 5.0) is definitively inactive at pAct >= 6.0
        assert resolve_activity_label(5.0, "upper", threshold=6.0) is False
        # IC50 > 100 nM (pAct <= 7.0) does NOT settle pAct >= 6.0 -> None
        assert resolve_activity_label(7.0, "upper", threshold=6.0) is None
        # IC50 < 10 nM (pAct >= 8.0) is definitively active at pAct >= 6.0
        assert resolve_activity_label(8.0, "lower", threshold=6.0) is True


class TestChEMBLSearchTool:
    @pytest.mark.asyncio
    async def test_single_target_by_query_stores_labeled_csv(self, monkeypatch, storage):
        routes = {
            "/chembl/api/data/target/search.json": (
                200,
                {
                    "targets": [
                        {
                            "target_chembl_id": "CHEMBL203",
                            "pref_name": "Epidermal growth factor receptor",
                            "organism": "Homo sapiens",
                            "target_type": "SINGLE PROTEIN",
                            "target_components": [
                                {
                                    "target_component_synonyms": [
                                        {"component_synonym": "EGFR"}
                                    ]
                                }
                            ],
                        }
                    ]
                },
            ),
            "/chembl/api/data/activity.json": (
                200,
                {
                    "page_meta": {"total_count": 3},
                    "activities": [
                        {
                            "molecule_chembl_id": "CHEMBL939",
                            "canonical_smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
                            "standard_type": "IC50",
                            "standard_relation": "=",
                            "standard_value": "23",
                            "standard_units": "nM",
                            "assay_chembl_id": "CHEMBL674001",
                        },
                        {
                            "molecule_chembl_id": "CHEMBL_INACT",
                            "canonical_smiles": "c1ccccc1",
                            "standard_type": "IC50",
                            "standard_relation": ">",
                            "standard_value": "25000",
                            "standard_units": "nM",
                            "assay_chembl_id": "CHEMBL674002",
                        },
                        {
                            "molecule_chembl_id": "CHEMBL_CENS",
                            "canonical_smiles": "CC(=O)Nc1ccc(O)cc1",
                            "standard_type": "IC50",
                            "standard_relation": ">",
                            "standard_value": "200",
                            "standard_units": "nM",
                            "assay_chembl_id": "CHEMBL674003",
                        },
                    ],
                },
            ),
        }
        transport = _mock_transport(routes)
        real_client = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: real_client(transport=transport, timeout=kw.get("timeout", 10.0)),
        )

        tool = ChEMBLSearchTool()
        tool._storage = storage
        res = await tool.execute({"target_query": "EGFR"})
        assert res.content_type != ContentType.ERROR
        assert isinstance(res.data, str) and res.data.startswith("csv_")
        assert res.metadata["target_chembl_id"] == "CHEMBL203"
        assert res.metadata["num_actives"] == 1
        assert res.metadata["num_inactives"] == 1
        assert res.metadata["num_undetermined"] == 1

        csv_bytes = await storage.retrieve(res.data)
        rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
        by_id = {r["molecule_chembl_id"]: r for r in rows}
        assert by_id["CHEMBL939"]["active"] == "true"
        assert by_id["CHEMBL_INACT"]["active"] == "false"
        assert by_id["CHEMBL_CENS"]["active"] == ""

    @pytest.mark.asyncio
    async def test_selectivity_pairing_matches_endpoint_families_and_retries_503(
        self, monkeypatch, storage
    ):
        attempts = {"count": 0}

        def activity_handler(request: httpx.Request) -> httpx.Response:
            tid = request.url.params.get("target_chembl_id")
            if tid == "CHEMBL230" and attempts["count"] == 0:
                attempts["count"] += 1
                return httpx.Response(503, json={"error": "busy"})
            if tid == "CHEMBL230":  # COX-2
                return httpx.Response(
                    200,
                    json={
                        "page_meta": {"total_count": 3},
                        "activities": [
                            # Celecoxib: 40 nM on COX-2 (IC50)
                            {
                                "molecule_chembl_id": "CHEMBL118",
                                "canonical_smiles": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
                                "standard_type": "IC50",
                                "standard_relation": "=",
                                "standard_value": "40",
                                "standard_units": "nM",
                            },
                            # Non-selective: 100 nM on COX-2 (IC50)
                            {
                                "molecule_chembl_id": "CHEMBL521",
                                "canonical_smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                                "standard_type": "IC50",
                                "standard_relation": "=",
                                "standard_value": "100",
                                "standard_units": "nM",
                            },
                            # Mismatched endpoint (IC50 on COX-2, Ki on COX-1 -> must NOT join!)
                            {
                                "molecule_chembl_id": "CHEMBL_MISMATCH",
                                "canonical_smiles": "CCO",
                                "standard_type": "IC50",
                                "standard_relation": "=",
                                "standard_value": "10",
                                "standard_units": "nM",
                            },
                        ],
                    },
                )
            # COX-1 (CHEMBL221)
            return httpx.Response(
                200,
                json={
                    "page_meta": {"total_count": 3},
                    "activities": [
                        # Celecoxib: > 10000 nM on COX-1 (censored upper bound settles >=10x selectivity!)
                        {
                            "molecule_chembl_id": "CHEMBL118",
                            "canonical_smiles": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
                            "standard_type": "IC50",
                            "standard_relation": ">",
                            "standard_value": "10000",
                            "standard_units": "nM",
                        },
                        # Non-selective: 80 nM on COX-1
                        {
                            "molecule_chembl_id": "CHEMBL521",
                            "canonical_smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                            "standard_type": "IC50",
                            "standard_relation": "=",
                            "standard_value": "80",
                            "standard_units": "nM",
                        },
                        # Ki instead of IC50
                        {
                            "molecule_chembl_id": "CHEMBL_MISMATCH",
                            "canonical_smiles": "CCO",
                            "standard_type": "Ki",
                            "standard_relation": "=",
                            "standard_value": "5000",
                            "standard_units": "nM",
                        },
                    ],
                },
            )

        routes = {
            "/chembl/api/data/target/CHEMBL230.json": (
                200,
                {
                    "target_chembl_id": "CHEMBL230",
                    "pref_name": "Cyclooxygenase-2",
                    "organism": "Homo sapiens",
                    "target_type": "SINGLE PROTEIN",
                },
            ),
            "/chembl/api/data/target/CHEMBL221.json": (
                200,
                {
                    "target_chembl_id": "CHEMBL221",
                    "pref_name": "Cyclooxygenase-1",
                    "organism": "Homo sapiens",
                    "target_type": "SINGLE PROTEIN",
                },
            ),
            "/chembl/api/data/activity.json": activity_handler,
        }
        transport = _mock_transport(routes)
        real_client = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: real_client(transport=transport, timeout=kw.get("timeout", 10.0)),
        )

        tool = ChEMBLSearchTool()
        tool.BACKOFF_SECONDS = 0.01
        tool._storage = storage
        res = await tool.execute(
            {
                "target_chembl_id": "CHEMBL230",
                "counter_target_chembl_id": "CHEMBL221",
            }
        )
        assert res.content_type != ContentType.ERROR
        assert attempts["count"] == 1  # Retried 503 and recovered
        assert res.metadata["num_compounds"] == 2  # CHEMBL_MISMATCH excluded
        assert res.metadata["num_selective"] == 1
        assert res.metadata["num_nonselective"] == 1
