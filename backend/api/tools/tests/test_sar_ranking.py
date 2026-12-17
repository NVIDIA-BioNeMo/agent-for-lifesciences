# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SAR ranking metrics, `rank_by_labeled_actives`, and Candidate Ledger integration."""

from __future__ import annotations

import pytest

from api.conversations.candidates import (
    capture_from_result,
    reset_candidates_source,
    set_candidates_source,
)
from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools.base import ContentType
from api.tools.candidates import BestCandidateTool, QueryCandidatesTool, RecordCandidatesTool
from api.tools.sar_metrics import bedroc, enrichment_factor, evaluate_ranking, roc_auc
from api.tools.sar_ranking import RankByLabeledActivesTool


class TestSarMetrics:
    def test_roc_auc_bedroc_and_ef_on_clean_separation(self):
        scores = [0.95, 0.90, 0.85, 0.80, 0.20, 0.15, 0.10, 0.05, 0.02, 0.01]
        labels = [True, True, True, True, False, False, False, False, False, False]
        assert roc_auc(scores, labels) == pytest.approx(1.0)
        assert bedroc(scores, labels) == pytest.approx(1.0, abs=1e-4)
        ef5, n5 = enrichment_factor(scores, labels, fraction=0.20)
        assert n5 == 2
        assert ef5 == pytest.approx(2.5)

        report = evaluate_ranking(scores, labels, seed=42)
        assert report["roc_auc"] == 1.0
        assert report["beats_chance"] is True
        assert report["inverted"] is False

    def test_inverted_ranking_is_detected(self):
        scores = [0.01, 0.02, 0.03, 0.04, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
        labels = [True, True, True, True, False, False, False, False, False, False]
        report = evaluate_ranking(scores, labels, seed=7)
        assert report["roc_auc"] == 0.0
        assert report["beats_chance"] is False
        assert report["inverted"] is True
        assert "anti-correlated" in (report["warning"] or "")


class TestRankByLabeledActivesTool:
    @pytest.mark.asyncio
    async def test_ranks_session_ledger_candidates_and_evaluates_existing_score(
        self, monkeypatch
    ):
        storage = DataStorageService(repository=InMemoryDataArtifactRepository())
        ledger_rows: list[dict] = []
        tok = set_candidates_source(lambda: ledger_rows)
        try:
            # 1. Seed session Candidate Ledger via record_candidates
            rec_tool = RecordCandidatesTool()
            await rec_tool.execute(
                {
                    "candidates": [
                        {"smiles": "Cc1ccc(S(N)(=O)=O)cc1", "origin": "analog_1"},
                        {"smiles": "CCCCCCCCCC", "origin": "analog_2"},
                    ]
                }
            )

            # 2. Store a labeled CSV containing an existing docking column (`affinity_kcal_mol`, lower is better!)
            csv_text = (
                "molecule_chembl_id,smiles,pactivity,bound,active,affinity_kcal_mol\n"
                "ACT1,Nc1ccc(S(N)(=O)=O)cc1,8.1,exact,true,-9.8\n"
                "ACT2,COc1ccc(S(N)(=O)=O)cc1,7.8,exact,true,-9.4\n"
                "ACT3,Clc1ccc(S(N)(=O)=O)cc1,7.5,exact,true,-9.1\n"
                "INACT1,CCCCCC,4.5,upper,false,-5.2\n"
                "INACT2,CCCCCCC,4.3,upper,false,-5.5\n"
                "INACT3,CCCCCCCC,4.2,upper,false,-5.0\n"
            )
            csv_ref = await storage.store(
                data_type="csv", content=csv_text.encode("utf-8")
            )

            tool = RankByLabeledActivesTool()
            tool._storage = storage

            async def fake_rdkit_call(endpoint: str, method: str = "POST", json_data=None, **kw):
                assert endpoint == "/sar-rank"
                assert len(json_data["labeled"]) == 6
                # Candidates were auto-loaded from session ledger!
                assert len(json_data["candidates"]) == 2
                return {
                    "success": True,
                    "mode": "differential_knn",
                    "k": 1,
                    "num_labeled_valid": 6,
                    "num_actives": 3,
                    "num_inactives": 3,
                    "loo_results": [
                        {"id": "ACT1", "smiles": "Nc1ccc(S(N)(=O)=O)cc1", "active": True, "loo_score": 0.62, "max_active_tanimoto": 0.72, "max_inactive_tanimoto": 0.10},
                        {"id": "ACT2", "smiles": "COc1ccc(S(N)(=O)=O)cc1", "active": True, "loo_score": 0.58, "max_active_tanimoto": 0.70, "max_inactive_tanimoto": 0.12},
                        {"id": "ACT3", "smiles": "Clc1ccc(S(N)(=O)=O)cc1", "active": True, "loo_score": 0.60, "max_active_tanimoto": 0.72, "max_inactive_tanimoto": 0.12},
                        {"id": "INACT1", "smiles": "CCCCCC", "active": False, "loo_score": -0.55, "max_active_tanimoto": 0.10, "max_inactive_tanimoto": 0.65},
                        {"id": "INACT2", "smiles": "CCCCCCC", "active": False, "loo_score": -0.60, "max_active_tanimoto": 0.12, "max_inactive_tanimoto": 0.72},
                        {"id": "INACT3", "smiles": "CCCCCCCC", "active": False, "loo_score": -0.58, "max_active_tanimoto": 0.12, "max_inactive_tanimoto": 0.70},
                    ],
                    "candidate_results": [
                        {
                            "id": "ledger_1",
                            "smiles": "Cc1ccc(S(N)(=O)=O)cc1",
                            "sar_score": 0.68,
                            "max_active_tanimoto": 0.78,
                            "max_inactive_tanimoto": 0.10,
                            "nearest_active_id": "ACT1",
                            "in_labeled_set": False,
                            "known_active": None,
                        },
                        {
                            "id": "ledger_2",
                            "smiles": "CCCCCCCCCC",
                            "sar_score": -0.62,
                            "max_active_tanimoto": 0.08,
                            "max_inactive_tanimoto": 0.70,
                            "nearest_active_id": "ACT2",
                            "in_labeled_set": False,
                            "known_active": None,
                        },
                    ],
                }

            monkeypatch.setattr(tool, "_call_service", fake_rdkit_call)

            res = await tool.execute(
                {
                    "labeled_csv_ref": csv_ref,
                    "evaluate_score_column": "affinity_kcal_mol",
                }
            )
            assert res.content_type != ContentType.ERROR
            assert isinstance(res.data, str) and res.data.startswith("csv_")
            assert res.metadata["loo_roc_auc"] == 1.0
            # Verify lower-is-better orientation on affinity_kcal_mol gave AUC 1.0 (not 0.0!)
            eval_metrics = res.metadata["evaluated_score_metrics"]
            assert eval_metrics["lower_is_better"] is True
            assert eval_metrics["roc_auc"] == 1.0
            assert eval_metrics["beats_chance"] is True

            # Verify capture_from_result AND best_candidate(rank_by="sar_score") work!
            captured = capture_from_result("rank_by_labeled_actives", res)
            assert len(captured) == 2

            best = await BestCandidateTool().execute(
                {"rank_by": "sar_score", "passing_only": False}
            )
            assert best.content_type != ContentType.ERROR
            assert best.metadata["best_smiles"] == "Cc1ccc(S(N)(=O)=O)cc1"

            queried = await QueryCandidatesTool().execute({"rank_by": "sar_score"})
            assert "0.68" in (queried.data or "")
        finally:
            reset_candidates_source(tok)
