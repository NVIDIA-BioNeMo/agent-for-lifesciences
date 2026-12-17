# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Container tests for RDKit Morgan k-NN SAR scoring (`app/sar_ranking.py` & `POST /sar-rank`)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.sar_ranking import score_against_labeled

client = TestClient(app)


class TestScoreAgainstLabeled:
    def test_loo_holds_out_self_and_canonical_duplicates(self):
        # Sulfonamide actives vs long-alkane inactives; include a non-canonical duplicate
        # of ACT1 ("c1cc(N)ccc1S(N)(=O)=O" == "Nc1ccc(S(N)(=O)=O)cc1") to verify
        # canonical duplicate hold-out prevents Tanimoto 1.0 self-leakage!
        labeled = [
            {"id": "ACT1", "smiles": "Nc1ccc(S(N)(=O)=O)cc1", "active": True},
            {"id": "ACT1_DUP", "smiles": "c1cc(N)ccc1S(N)(=O)=O", "active": True},
            {"id": "ACT2", "smiles": "Cc1ccc(S(N)(=O)=O)cc1", "active": True},
            {"id": "INACT1", "smiles": "CCCCCCCCCC", "active": False},
            {"id": "INACT2", "smiles": "CCCCCCCCCCCC", "active": False},
        ]
        candidates = [
            {"id": "Q_SULFA", "smiles": "COc1ccc(S(N)(=O)=O)cc1"},
            {"id": "Q_ALKANE", "smiles": "CCCCCCCCCCCCCC"},
        ]

        report, err = score_against_labeled(labeled, candidates, k=1)
        assert err is None and report is not None
        assert report["mode"] == "differential_knn"

        loo_by_id = {r["id"]: r for r in report["loo_results"]}
        # ACT1 must NOT match ACT1_DUP at Tanimoto 1.0; its nearest active must be ACT2 (< 1.0)!
        assert loo_by_id["ACT1"]["max_active_tanimoto"] < 0.99
        assert loo_by_id["ACT1"]["nearest_active_id"] == "ACT2"
        assert loo_by_id["ACT1"]["loo_score"] > 0.2
        assert loo_by_id["INACT1"]["loo_score"] < -0.2

        # Candidates ordered highest sar_score first
        cands = report["candidate_results"]
        assert [c["id"] for c in cands] == ["Q_SULFA", "Q_ALKANE"]
        assert cands[0]["sar_score"] > 0.3
        assert cands[1]["sar_score"] < -0.3

    def test_active_only_mode_and_fastapi_endpoint(self):
        resp = client.post(
            "/sar-rank",
            json={
                "labeled": [
                    {"id": "HIT1", "smiles": "c1ccc2ncnc(Nc3ccccc3)c2c1", "active": True},
                    {"id": "BAD", "smiles": "not_a_smiles", "active": True},
                ],
                "candidates": [
                    {"id": "ANALOG", "smiles": "Fc1ccc(Nc2ncnc3ccccc23)cc1"},
                    {"id": "UNRELATED", "smiles": "CCCCCCO"},
                ],
                "k": 1,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["mode"] == "active_similarity_knn"
        assert len(body["invalid_labeled"]) == 1
        assert body["loo_results"] == []
        assert [c["id"] for c in body["candidate_results"]] == ["ANALOG", "UNRELATED"]
        assert body["candidate_results"][0]["sar_score"] > body["candidate_results"][1]["sar_score"]
