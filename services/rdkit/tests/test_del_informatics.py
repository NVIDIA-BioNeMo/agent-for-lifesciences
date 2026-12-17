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

"""Tests for DEL curation (linker cleavage/dedup), BRICS synthons, and PU-bagged ML."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.del_informatics import analyze_del, curate_del
from app.main import app


class TestDelCurate:
    def test_cleaves_propargyl_amide_and_peg_linkers_and_aggregates_counts(self):
        # Same core attached to a propargyl-amide linker, a PEG2-amide linker,
        # and a methyl-capped off-DNA reference should collapse after cleavage!
        records = [
            {
                "id": "r1",
                "smiles": "c1ccc(cc1)C(=O)NCC#C",
                "target_count": 15,
                "counter_count": 2,
            },
            {
                "id": "r2",
                "smiles": "c1ccc(cc1)C(=O)NCCOCCO",
                "target_count": 10,
                "counter_count": 1,
            },
            {
                "id": "r3",
                "smiles": "Cc1ccccc1",
                "target_count": 5,
                "counter_count": 0,
            },
            {
                "id": "r4",
                "smiles": "c1ccncc1[*]",
                "target_count": 8,
                "counter_count": 1,
            },
        ]
        report, err = curate_del(records, cap_with_methyl=True, dedup=True)
        assert err is None
        assert report is not None
        assert report["linkers_cleaved"] == 3
        # r1, r2, and r3 all become toluene (Cc1ccccc1) and sum counts!
        assert report["unique_count"] == 2
        assert report["duplicates_merged"] == 2
        by_smi = {r["smiles"]: r for r in report["curated"]}
        toluene = by_smi["Cc1ccccc1"]
        assert toluene["target_count"] == 30
        assert toluene["counter_count"] == 3
        assert toluene["merged_count"] == 3
        assert "Cc1cccnc1" in by_smi

    def test_invalid_custom_linker_smarts_rejected(self):
        report, err = curate_del(
            [{"id": "a", "smiles": "CCO", "count": 1}],
            linker_smarts=["[bad_smarts"],
        )
        assert report is None
        assert err and "Invalid linker SMARTS" in err

    def test_cleaves_methylamide_headpiece_peg_and_eda_spacers(self):
        """WuXi/HitGen DEL exports use CNC(=O) caps, PEG-amide, and EDA-amide spacers."""
        records = [
            {"id": "cap", "smiles": "CNC(=O)c1ccc(F)cc1", "target_count": 12},
            {"id": "peg", "smiles": "CNC(=O)CCOCCc1ccc(F)cc1", "target_count": 8},
            {"id": "eda", "smiles": "CNC(=O)CCNC(=O)c1ccc(F)cc1", "target_count": 5},
            # Internal secondary amide (NOT terminal CH3-NH-C(=O)) must stay intact!
            {"id": "internal", "smiles": "CCCC(=O)NCCc1ccccc1", "target_count": 3},
        ]
        report, err = curate_del(records, cap_with_methyl=True, dedup=True)
        assert err is None and report is not None
        assert report["linkers_cleaved"] == 3
        by_smi = {r["smiles"]: r for r in report["curated"]}
        # All three fluorophenyl DEL tags collapse to 4-fluorotoluene
        assert "Cc1ccc(F)cc1" in by_smi
        assert by_smi["Cc1ccc(F)cc1"]["target_count"] == 25
        assert by_smi["Cc1ccc(F)cc1"]["merged_count"] == 3
        # Internal amide preserved untouched
        assert "CCCC(=O)NCCc1ccccc1" in by_smi
        assert by_smi["CCCC(=O)NCCc1ccccc1"]["linker_cleaved"] is False

        # Opting out of methylamide_cap cleavage keeps simple CNC(=O) intact
        report_no_cap, err2 = curate_del(
            [{"id": "cap", "smiles": "CNC(=O)c1ccc(F)cc1", "target_count": 12}],
            cleave_methylamide_cap=False,
        )
        assert err2 is None and report_no_cap is not None
        assert report_no_cap["linkers_cleaved"] == 0

    def test_rejects_non_organic_metal_lanthanide_dna_tags(self):
        """Lanthanide/metal DNA-tag markers like [Dy] must be rejected into invalid."""
        records = [
            {"id": "dy_tag", "smiles": "[Dy]NC(=O)c1ccccc1", "target_count": 40},
            {"id": "organic", "smiles": "CNC(=O)c1ccccc1", "target_count": 10},
        ]
        report, err = curate_del(records, cap_with_methyl=True, dedup=True)
        assert err is None and report is not None
        assert report["valid_count"] == 1
        assert len(report["invalid"]) == 1
        assert report["invalid"][0]["id"] == "dy_tag"
        assert "Dy" in report["invalid"][0]["error"]
        assert all("[Dy]" not in r["smiles"] for r in report["curated"])


class TestDelAnalyze:
    def _synthetic_del_dataset(self) -> list[dict]:
        # Enriched family: sulfonamide + aromatic/heterocycle synthons (high target, low counter).
        enriched_cores = [
            "c1ccccc1S(=O)(=O)Nc2ccc(C)cc2",
            "c1ccccc1S(=O)(=O)Nc2ccc(F)cc2",
            "c1ccccc1S(=O)(=O)Nc2ccc(Cl)cc2",
            "c1ccccc1S(=O)(=O)Nc2ccc(OC)cc2",
            "c1ccncc1S(=O)(=O)Nc2ccc(C)cc2",
            "c1ccncc1S(=O)(=O)Nc2ccc(F)cc2",
            "c1ccncc1S(=O)(=O)Nc2ccc(Cl)cc2",
            "c1ccncc1S(=O)(=O)Nc2ccc(OC)cc2",
            "c1ccc(C)cc1S(=O)(=O)Nc2ccncc2",
            "c1ccc(F)cc1S(=O)(=O)Nc2ccncc2",
            "c1ccc(Cl)cc1S(=O)(=O)Nc2ccncc2",
            "c1ccc(OC)cc1S(=O)(=O)Nc2ccncc2",
        ]
        # Background / unlabeled family: aliphatic amides & ethers (low target, variable counter).
        bg_cores = [
            "CCCC(=O)NCCc1ccccc1",
            "CCCCC(=O)NCCc1ccc(C)cc1",
            "CCCCCC(=O)NCCc1ccc(F)cc1",
            "CCC(=O)N(C)CCc1ccccc1",
            "CCCC(=O)N(C)CCc1ccc(OC)cc1",
            "CC(C)CC(=O)NCCc1ccncc1",
            "CCOCCOCC(=O)NCCC",
            "CCCOCC(=O)NCCCC",
            "CCCCOCC(=O)NCC(C)C",
            "CC(C)C(=O)N1CCN(CC1)C",
            "CCC(=O)N1CCN(CC1)CC",
            "CCCC(=O)N1CCN(CC1)CCC",
            "CC(C)CC(=O)N1CCCC1",
            "CCCCC(=O)N1CCCCC1",
            "CC(C)C(=O)NCC1CCCCC1",
            "CCCC(=O)NCC1CCCOC1",
            "CCOC(=O)c1ccc(C)cc1",
            "CCCOC(=O)c1ccc(F)cc1",
            "CCCCOC(=O)c1ccc(Cl)cc1",
            "CC(C)OC(=O)c1ccncc1",
            "CCCCN(C)C(=O)Cc1ccccc1",
            "CCCCCN(C)C(=O)Cc1ccc(C)cc1",
            "CC(C)CN(C)C(=O)Cc1ccc(OC)cc1",
            "CC1CCN(CC1)C(=O)CCC",
        ]
        rows = []
        for i, smi in enumerate(enriched_cores):
            rows.append({
                "id": f"hit_{i + 1}",
                "smiles": smi,
                "target_count": 40 + i * 3,
                "counter_count": 1,
                "matrix_count": 0,
            })
        for i, smi in enumerate(bg_cores):
            rows.append({
                "id": f"bg_{i + 1}",
                "smiles": smi,
                "target_count": i % 2,
                "counter_count": 5 if i % 4 == 0 else 0,
                "matrix_count": 1,
            })
        return rows

    def test_brics_synthon_enrichment_and_pu_bagging_end_to_end(self):
        rows = self._synthetic_del_dataset()
        candidates = [
            {"id": "cand_like_hit", "smiles": "c1ccc(Br)cc1S(=O)(=O)Nc2ccc(C)cc2"},
            {"id": "cand_like_bg", "smiles": "CCCCC(=O)N(C)CCc1ccccc1"},
        ]
        report, err = analyze_del(
            rows,
            candidates=candidates,
            enrichment_threshold=5.0,
            n_bags=8,
            cv_folds=3,
            model_type="random_forest",
            seed=42,
        )
        assert err is None
        assert report is not None
        assert report["summary"]["n_enriched"] == 12
        assert report["cv_metrics"]["evaluated"] is True
        assert report["cv_metrics"]["roc_auc"] >= 0.75
        assert report["selectivity_cv_metrics"]["evaluated"] is True

        # Enriched sulfonamide monosynthon should surface with low FDR q_value.
        assert len(report["monosynthons"]) >= 1
        assert report["monosynthons"][0]["enrichment_ratio"] > 1.5
        assert report["monosynthons"][0]["q_value"] <= 0.1

        # Candidate scoring ranks the sulfonamide analogue above the aliphatic amide.
        assert len(report["scored_candidates"]) == 2
        assert report["scored_candidates"][0]["id"] == "cand_like_hit"
        assert (
            report["scored_candidates"][0]["pu_score"]
            > report["scored_candidates"][1]["pu_score"]
        )
        assert "pu_uncertainty" in report["scored_candidates"][0]
        assert "selectivity_score" in report["scored_candidates"][0]

    def test_del_endpoints_via_fastapi(self):
        client = TestClient(app)
        cur_resp = client.post(
            "/del-curate",
            json={
                "records": [
                    {"id": "a", "smiles": "c1ccccc1C(=O)NCC#C", "target_count": 20},
                    {"id": "b", "smiles": "Cc1ccccc1", "target_count": 5},
                ]
            },
        )
        assert cur_resp.status_code == 200
        body = cur_resp.json()
        assert body["success"] is True
        assert body["unique_count"] == 1
        assert body["curated"][0]["target_count"] == 25

        ana_resp = client.post(
            "/del-analyze",
            json={
                "records": self._synthetic_del_dataset(),
                "model_type": "hist_gb",
                "n_bags": 5,
                "cv_folds": 3,
            },
        )
        assert ana_resp.status_code == 200
        ana_body = ana_resp.json()
        assert ana_body["success"] is True
        assert ana_body["cv_metrics"]["model_type"] == "hist_gb"
