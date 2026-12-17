# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Phase 6 SAR modeling (XGBoost + Chemprop v2 MPNN, scaffold CV, epistemic std, OOD, GPU/CPU fallback)."""

from __future__ import annotations

from app.sar import detect_compute_device, predict_sar_model, train_sar_model


SAMPLE_REGRESSION_DATA = [
    {"smiles": "c1ccccc1C(=O)Nc2ccc(F)cc2", "y": 7.8},
    {"smiles": "c1ccccc1C(=O)Nc2ccc(Cl)cc2", "y": 7.5},
    {"smiles": "c1ccncc1C(=O)Nc2ccc(F)cc2", "y": 8.1},
    {"smiles": "c1ccncc1C(=O)Nc2ccc(Cl)cc2", "y": 7.9},
    {"smiles": "c1cnc2ccccc2c1C(=O)N", "y": 6.8},
    {"smiles": "c1ccc2[nH]ccc2c1C(=O)N", "y": 6.6},
    {"smiles": "CC(C)CC(=O)NC1CCCCC1", "y": 4.9},
    {"smiles": "CCCC(=O)NC1CCCCC1", "y": 4.5},
    {"smiles": "CCCCC(=O)N1CCNCC1", "y": 4.7},
    {"smiles": "CCCCCC(=O)N1CCOCC1", "y": 4.3},
    {"smiles": "c1ccoc1C(=O)Nc2ccccc2", "y": 6.9},
    {"smiles": "c1ccsc1C(=O)Nc2ccccc2", "y": 7.1},
]


def test_detect_compute_device_reports_cpu_or_cuda():
    info = detect_compute_device("auto")
    assert info["device_selected"] in ("cpu", "cuda")
    cpu_info = detect_compute_device("cpu")
    assert cpu_info["device_selected"] == "cpu"


def test_xgboost_scaffold_cv_regression_uncertainty_and_ood():
    trained = train_sar_model(
        SAMPLE_REGRESSION_DATA,
        task="regression",
        model_type="xgboost",
        n_folds=3,
        device="auto",
        n_estimators=40,
        target_name="pIC50",
    )
    assert trained["success"] is True
    assert trained["device_used"] in ("cpu", "cuda")
    assert trained["num_samples"] == 12
    assert trained["num_scaffolds"] >= 4
    assert "rmse" in trained["cv_metrics"] and trained["cv_metrics"]["rmse"] is not None
    assert trained["model_bundle_base64"]

    preds = predict_sar_model(
        trained["model_bundle_base64"],
        candidates=[
            {"id": "in_domain_aryl", "smiles": "c1ccncc1C(=O)Nc2ccc(Br)cc2"},
            {"id": "ood_steroid_like", "smiles": "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C"},
        ],
    )
    assert preds["success"] is True
    by_id = {p["id"]: p for p in preds["predictions"]}
    assert by_id["in_domain_aryl"]["epistemic_std"] >= 0.0
    assert by_id["in_domain_aryl"]["max_train_tanimoto"] > by_id["ood_steroid_like"]["max_train_tanimoto"]
    assert by_id["ood_steroid_like"]["out_of_domain"] is True


def test_xgboost_scaffold_cv_classification():
    cls_data = [
        {"smiles": d["smiles"], "y": 1 if d["y"] >= 6.5 else 0}
        for d in SAMPLE_REGRESSION_DATA
    ]
    trained = train_sar_model(cls_data, task="classification", model_type="xgboost", n_folds=3, n_estimators=30)
    assert trained["success"] is True
    assert trained["cv_metrics"]["roc_auc"] is not None
    preds = predict_sar_model(trained["model_bundle_base64"], [{"id": "c1", "smiles": "c1ccccc1C(=O)Nc2ccc(F)cc2"}])
    assert 0.0 <= preds["predictions"][0]["prediction"] <= 1.0


def test_chemprop_v2_mpnn_scaffold_cv_roundtrip():
    trained = train_sar_model(
        SAMPLE_REGRESSION_DATA,
        task="regression",
        model_type="chemprop",
        n_folds=2,
        epochs=3,
        device="auto",
    )
    assert trained["success"] is True
    assert trained["model_type"] == "chemprop"
    assert trained["device_used"] in ("cpu", "cuda")
    preds = predict_sar_model(
        trained["model_bundle_base64"],
        [{"id": "mpnn_test", "smiles": "c1ccncc1C(=O)Nc2ccc(F)cc2"}],
    )
    assert preds["success"] is True
    assert len(preds["predictions"]) == 1
    assert preds["predictions"][0]["epistemic_std"] >= 0.0
