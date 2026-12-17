# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Phase 6 pure-CPU cheminformatics (rdMMPA, rdRGroupDecomposition, Butina/MaxMin, Aggregator alerts)."""

from __future__ import annotations

import sys

from app.sar_cheminf import check_aggregators, mmp_analyze, rgroup_decompose, select_diverse_compounds


def test_mmp_analyze_identifies_consistent_transform_and_activity_cliff():
    series = [
        {"id": "A1", "smiles": "O=C(Nc1ccccc1)c2ccccc2", "activity": 5.5},
        {"id": "A2", "smiles": "O=C(Nc1ccc(F)cc1)c2ccccc2", "activity": 7.4},
        {"id": "B1", "smiles": "O=C(Nc1ccccc1)c2ccncc2", "activity": 6.0},
        {"id": "B2", "smiles": "O=C(Nc1ccc(F)cc1)c2ccncc2", "activity": 7.8},
    ]
    res = mmp_analyze(series, max_cuts=1, min_pairs=1, activity_cliff_delta=1.5)
    assert res["success"] is True
    assert res["num_transforms"] >= 1
    assert res["num_activity_cliffs"] >= 1
    assert any(t["count"] >= 2 and t["mean_delta"] > 1.5 for t in res["transforms"])
    assert "torch" not in sys.modules


def test_rgroup_decompose_auto_mcs_and_explicit_core():
    series = [
        {"id": "R1", "smiles": "O=C(O)c1ccc(F)cc1", "activity": 7.5},
        {"id": "R2", "smiles": "O=C(O)c1ccc(Cl)cc1", "activity": 7.0},
        {"id": "R3", "smiles": "O=C(O)c1ccc(OC)cc1", "activity": 6.1},
    ]
    res = rgroup_decompose(series, core_smarts="O=C(O)c1ccccc1")
    assert res["success"] is True
    assert res["num_matched"] == 3
    assert len(res["rgroup_columns"]) >= 1
    assert len(res["table"]) == 3

    res_auto = rgroup_decompose(series)
    assert res_auto["success"] is True
    assert res_auto["num_matched"] == 3


def test_diversity_selection_maxmin_and_butina():
    pool = [
        {"id": "C1", "smiles": "O=C(O)c1ccccc1"},
        {"id": "C2", "smiles": "O=C(O)c1ccc(F)cc1"},
        {"id": "C3", "smiles": "O=C(O)c1ccc(Cl)cc1"},
        {"id": "C4", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
        {"id": "C5", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"},
        {"id": "C6", "smiles": "c1ccc2nc3ccccc3cc2c1"},
    ]
    mm = select_diverse_compounds(pool, n_pick=3, method="maxmin")
    assert mm["success"] is True
    assert mm["num_selected"] == 3

    bt = select_diverse_compounds(pool, n_pick=4, method="butina", butina_cutoff=0.45)
    assert bt["success"] is True
    assert bt["num_clusters"] >= 3
    assert bt["num_selected"] >= 3


def test_aggregator_alerts_flag_known_aggregator_and_pass_clean_drug():
    res = check_aggregators([
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",  # quercetin (known Shoichet aggregator)
        "CC(=O)Nc1ccc(O)cc1",  # acetaminophen (clean non-aggregator)
    ])
    assert res["success"] is True
    assert res["results"][0]["risk"] == "high"
    assert res["results"][0]["nearest_known_aggregator"] == "quercetin"
    assert res["results"][1]["risk"] == "low"
    assert "torch" not in sys.modules
