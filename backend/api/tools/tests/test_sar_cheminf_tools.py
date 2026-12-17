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

"""Unit tests for Phase 6 SAR ML & Cheminformatics tools and ledger direction."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from api.conversations.candidates import is_lower_better
from api.tools.sar_cheminf import (
    MmpAnalyzeTool,
    PredictSarModelTool,
    RgroupDecomposeTool,
    SelectDiverseCompoundsTool,
    TrainSarModelTool,
)


class _MemStorage:
    def __init__(self) -> None:
        self.items: dict[str, bytes] = {}
        self.n = 0

    async def store(self, data_type: str, content: bytes | str, metadata: dict[str, Any] | None = None) -> str:
        self.n += 1
        ref = f"ref_{data_type}_{self.n}"
        self.items[ref] = content.encode() if isinstance(content, str) else content
        return ref

    async def retrieve(self, ref: str) -> bytes:
        return self.items[ref]


def test_sar_uncertainty_is_lower_better() -> None:
    assert is_lower_better("sar_uncertainty") is True
    assert is_lower_better("cnn_variance") is True


@pytest.mark.asyncio
async def test_train_and_predict_sar_model_roundtrip() -> None:
    storage = _MemStorage()
    csv_ref = await storage.store("csv", "id,smiles,pIC50\nc1,c1ccccc1,5.1\nc2,c1ccccc1O,6.2\n")

    train_tool = TrainSarModelTool()
    train_tool.set_storage(storage)
    with patch.object(
        train_tool,
        "_post_train",
        new=AsyncMock(
            return_value={
                "success": True,
                "model_type": "xgboost",
                "task": "regression",
                "target_name": "pIC50",
                "device_used": "cpu",
                "num_samples": 20,
                "num_scaffolds": 8,
                "n_folds": 5,
                "cv_metrics": {"rmse": 0.42, "r2": 0.78, "spearman_rho": 0.85},
                "model_bundle_base64": "ZmFrZV9idW5kbGU=",
            }
        ),
    ):
        res = await train_tool.execute({"dataset_ref": csv_ref, "model_type": "xgboost", "target_name": "pIC50"})
    assert res.content_type.value == "text"
    model_ref = res.metadata["model_ref"]
    assert model_ref in storage.items
    assert "device=cpu" in res.data

    pred_tool = PredictSarModelTool()
    pred_tool.set_storage(storage)
    with patch.object(
        pred_tool,
        "_post_predict",
        new=AsyncMock(
            return_value={
                "success": True,
                "model_type": "xgboost",
                "task": "regression",
                "target_name": "pIC50",
                "predictions": [
                    {
                        "id": "cand_1",
                        "smiles": "c1ccccc1F",
                        "prediction": 6.45,
                        "epistemic_std": 0.18,
                        "max_train_tanimoto": 0.72,
                        "out_of_domain": False,
                    },
                    {
                        "id": "cand_2",
                        "smiles": "CCCCCCCCCCCCCCCC",
                        "prediction": 4.90,
                        "epistemic_std": 0.91,
                        "max_train_tanimoto": 0.12,
                        "out_of_domain": True,
                    },
                ],
            }
        ),
    ):
        pres = await pred_tool.execute({"model_ref": model_ref, "candidate_smiles": ["c1ccccc1F", "CCCCCCCCCCCCCCCC"]})
    assert pres.content_type.value == "text"
    assert "OOD!" in pres.data
    assert pres.metadata["csv_ref"] in storage.items


@pytest.mark.asyncio
async def test_mmp_rgroup_and_diversity_tools() -> None:
    storage = _MemStorage()

    mmp_tool = MmpAnalyzeTool()
    mmp_tool.set_storage(storage)
    with patch.object(
        mmp_tool,
        "_post_mmp",
        new=AsyncMock(
            return_value={
                "success": True,
                "num_transforms": 1,
                "num_activity_cliffs": 1,
                "transforms": [{"transform": "[*:1]C >> [*:1]F", "count": 3, "mean_delta": 1.6, "std_delta": 0.1}],
                "activity_cliffs": [],
            }
        ),
    ):
        res = await mmp_tool.execute({"compounds": [{"smiles": "Cc1ccccc1", "activity": 5.0}, {"smiles": "Fc1ccccc1", "activity": 6.6}]})
    assert res.content_type.value == "text"
    assert "[*:1]C >> [*:1]F" in res.data

    rg_tool = RgroupDecomposeTool()
    rg_tool.set_storage(storage)
    with patch.object(
        rg_tool,
        "_post_rgroup",
        new=AsyncMock(
            return_value={
                "success": True,
                "core_smarts": "c1ccccc1",
                "rgroup_columns": ["R1"],
                "num_matched": 2,
                "num_unmatched": 0,
                "table": [{"id": "c1", "smiles": "Cc1ccccc1", "activity": 5.0, "Core": "c1ccccc1[*:1]", "R1": "C[*:1]"}],
            }
        ),
    ):
        rres = await rg_tool.execute({"compounds": [{"smiles": "Cc1ccccc1", "activity": 5.0}]})
    assert rres.content_type.value == "text"
    assert rres.metadata["csv_ref"] in storage.items

    div_tool = SelectDiverseCompoundsTool()
    div_tool.set_storage(storage)
    with patch.object(
        div_tool,
        "_post_rdkit",
        new=AsyncMock(
            side_effect=[
                {"success": True, "results": [{"index": 0, "risk": "low"}, {"index": 1, "risk": "high"}]},
                {
                    "success": True,
                    "method": "maxmin",
                    "num_selected": 1,
                    "selected": [{"id": "c1", "smiles": "CCO", "pick_rank": 1, "nearest_picked_tanimoto": 0.0}],
                },
            ]
        ),
    ):
        dres = await div_tool.execute(
            {
                "compounds": [{"id": "c1", "smiles": "CCO"}, {"id": "agg1", "smiles": "O=c1cc(-c2ccccc2)oc2ccccc12"}],
                "n_pick": 1,
                "max_per_scaffold": 1,
            }
        )
    assert dres.content_type.value == "text"
    assert dres.metadata["excluded_aggregators"] == ["agg1"]
    assert dres.metadata["csv_ref"] in storage.items


@pytest.mark.asyncio
async def test_predict_and_diversity_accept_bare_smiles_lists() -> None:
    storage = _MemStorage()
    storage.items["json_model"] = json.dumps({"model_bundle_base64": "ZmFrZQ=="})

    pred_tool = PredictSarModelTool()
    pred_tool.set_storage(storage)
    post_pred = AsyncMock(
        return_value={
            "success": True,
            "model_type": "xgboost",
            "task": "regression",
            "target_name": "pIC50",
            "predictions": [
                {"id": "cand_1", "smiles": "c1ccccc1F", "prediction": 7.1, "epistemic_std": 0.2, "max_train_tanimoto": 0.7, "out_of_domain": False}
            ],
        }
    )
    with patch.object(pred_tool, "_post_predict", new=post_pred):
        pres = await pred_tool.execute({"model_ref": "json_model", "candidates": ["c1ccccc1F"]})
    assert pres.content_type.value == "text"
    assert post_pred.await_args.args[0]["candidates"] == [{"id": "cand_1", "smiles": "c1ccccc1F"}]

    div_tool = SelectDiverseCompoundsTool()
    div_tool.set_storage(storage)
    post_rdkit = AsyncMock(
        side_effect=[
            {"success": True, "results": [{"index": 0, "risk": "low"}]},
            {
                "success": True,
                "method": "maxmin",
                "num_selected": 1,
                "selected": [{"id": "cmpd_1", "smiles": "CCO", "pick_rank": 1, "nearest_picked_tanimoto": 0.0}],
            },
        ]
    )
    with patch.object(div_tool, "_post_rdkit", new=post_rdkit):
        dres = await div_tool.execute({"compounds": ["CCO"], "n_pick": 1})
    assert dres.content_type.value == "text"
    assert dres.metadata["csv_ref"] in storage.items

