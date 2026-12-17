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

"""Backend tests for del_curate, del_analyze, pack routing, and candidate capture."""

from __future__ import annotations

import pytest

from api.conversations import candidates
from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools.base import ToolResult
from api.tools.del_informatics import DelAnalyzeTool, DelCurateTool
from api.tools.packs import PACKS_BY_ID, infer_intent_tools_from_text


class TestDelBackendTools:
    def test_del_tools_registered_in_pharmacophore_and_screening_pack(self):
        pack = PACKS_BY_ID["pharmacophore-and-screening"]
        assert "del_curate" in pack.tool_names
        assert "del_analyze" in pack.tool_names
        assert "del-informatics" in pack.skill_ids
        inferred = infer_intent_tools_from_text(
            "Curate this DNA-encoded library and run BRICS synthon enrichment with PU-bagged ML"
        )
        assert "del_curate" in inferred
        assert "del_analyze" in inferred

    @pytest.mark.asyncio
    async def test_del_curate_reads_csv_and_stores_curated_artifact(self, monkeypatch):
        storage = DataStorageService(repository=InMemoryDataArtifactRepository())
        raw_csv = "id,smiles,count_PGK2,count_PGK1\nc1,c1ccccc1C(=O)NCC#C,20,1\nc2,Cc1ccccc1,5,0\n"
        lib_ref = await storage.store(data_type="csv", content=raw_csv.encode("utf-8"))

        tool = DelCurateTool()
        tool._storage = storage

        captured = {}

        async def fake_call(endpoint, method, json_data, timeout):
            captured["endpoint"] = endpoint
            captured["payload"] = json_data
            return {
                "success": True,
                "input_count": 2,
                "valid_count": 2,
                "unique_count": 1,
                "duplicates_merged": 1,
                "linkers_cleaved": 1,
                "count_columns": ["count_PGK1", "count_PGK2"],
                "curated": [
                    {
                        "id": "c1",
                        "smiles": "Cc1ccccc1",
                        "count_PGK1": 1,
                        "count_PGK2": 25,
                        "linker_cleaved": True,
                        "matched_linker": "propargyl_amide_linker",
                        "merged_count": 2,
                    }
                ],
                "invalid": [],
            }

        monkeypatch.setattr(tool, "_call_service", fake_call)
        res = await tool.execute({"library_ref": lib_ref})
        assert captured["endpoint"] == "/del-curate"
        assert len(captured["payload"]["records"]) == 2
        curated_ref = res.metadata["curated_ref"]
        assert curated_ref and curated_ref.startswith("csv_")
        stored_text = (await storage.retrieve(curated_ref)).decode("utf-8")
        assert "Cc1ccccc1" in stored_text
        assert "25" in stored_text

    @pytest.mark.asyncio
    async def test_del_analyze_captures_pu_and_selectivity_scores_in_candidates(self, monkeypatch):
        storage = DataStorageService(repository=InMemoryDataArtifactRepository())
        csv_text = (
            "id,smiles,target_count,counter_count\n"
            + "\n".join(f"m{i},{'C' * (i + 2)}O,{20 if i < 6 else 1},{1 if i < 6 else 3}" for i in range(12))
            + "\n"
        )
        lib_ref = await storage.store(data_type="csv", content=csv_text.encode("utf-8"))

        tool = DelAnalyzeTool()
        tool._storage = storage

        async def fake_call(endpoint, method, json_data, timeout):
            assert endpoint == "/del-analyze"
            return {
                "success": True,
                "summary": {
                    "total_records": 12,
                    "n_enriched": 6,
                    "n_unlabeled": 6,
                    "unique_scaffolds": 4,
                    "unique_monosynthons": 3,
                    "unique_disynthons": 1,
                },
                "cv_metrics": {
                    "evaluated": True,
                    "folds": 3,
                    "n_bags": 10,
                    "model_type": "random_forest",
                    "roc_auc": 0.91,
                    "pr_auc": 0.88,
                    "ef_5pct": 2.0,
                    "ef_10pct": 1.8,
                },
                "selectivity_cv_metrics": {
                    "evaluated": True,
                    "roc_auc": 0.87,
                    "pr_auc": 0.82,
                    "ef_5pct": 2.0,
                },
                "monosynthons": [
                    {
                        "synthon": "*S(=O)(=O)N*",
                        "n_total": 6,
                        "n_enriched": 6,
                        "hit_rate": 1.0,
                        "enrichment_ratio": 2.0,
                        "p_value": 0.002,
                        "q_value": 0.006,
                        "mean_target_count": 20.0,
                        "mean_selectivity_ratio": 10.5,
                    }
                ],
                "disynthons": [],
                "scored_records": [
                    {
                        "id": "m0",
                        "smiles": "CCO",
                        "target_count": 20,
                        "enrichment": 10.5,
                        "enriched": True,
                        "pu_score": 0.92,
                        "pu_uncertainty": 0.04,
                        "selectivity_score": 0.89,
                        "selectivity_uncertainty": 0.05,
                        "scaffold": "CCO",
                    }
                ],
                "scored_candidates": [],
            }

        monkeypatch.setattr(tool, "_call_service", fake_call)
        res = await tool.execute(
            {
                "library_ref": lib_ref,
                "target_count_column": "target_count",
                "counter_count_column": "counter_count",
            }
        )
        assert res.metadata["ranked_ref"].startswith("csv_")
        assert res.metadata["synthons_ref"].startswith("csv_")

        captured_rows = candidates.capture_from_result("del_analyze", res)
        assert len(captured_rows) == 1
        assert captured_rows[0]["smiles"] == "CCO"
        assert captured_rows[0]["scores"]["del_pu_score"] == 0.92
        assert captured_rows[0]["scores"]["del_selectivity_score"] == 0.89
        assert candidates.is_lower_better("del_pu_uncertainty") is True
        assert candidates.is_lower_better("del_pu_score") is False
