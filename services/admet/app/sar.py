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

"""Project-specific SAR modeling with Murcko scaffold CV, epistemic uncertainty, and GPU/CPU fallback.

Supports two model families:
  1. `xgboost`: Morgan ECFP4 (2048 bits) + 9 RDKit 2D physicochemical descriptors
     with `tree_method="hist"` and automatic GPU (`device="cuda"`) -> CPU fallback.
  2. `chemprop`: Chemprop v2 message-passing neural network (MPNN) trained with
     PyTorch Lightning on GPU or CPU with automatic CPU fallback.

Every trained ensemble produces:
  - Leakage-free Murcko scaffold cross-validation metrics (R2/RMSE/MAE/Spearman or ROC-AUC/PR-AUC/F1)
  - Epistemic prediction uncertainty (standard deviation across fold models)
  - Applicability domain distance (max Morgan Tanimoto to training compounds, `out_of_domain` flag)
  - Explicit `device_used` ("cuda" | "cpu") reporting
  - Stateless base64 serialized model bundle for session-scoped storage
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import logging
import os
from collections import defaultdict
from typing import Any, Optional

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

OOD_TANIMOTO_FLOOR = 0.35
MAX_BUNDLE_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MiB decompression cap


def _safe_gzip_decompress(compressed: bytes, max_bytes: int = MAX_BUNDLE_UNCOMPRESSED_BYTES) -> bytes:
    with gzip.GzipFile(fileobj=io.BytesIO(compressed), mode="rb") as gz:
        data = gz.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"Model bundle exceeds maximum decompressed size ({max_bytes} bytes).")
    return data


def _serialize_torch_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Serialize a PyTorch state_dict into pure JSON-safe numpy bytes (zero pickle)."""
    out: dict[str, Any] = {}
    for k, tensor in state_dict.items():
        arr = tensor.detach().cpu().numpy()
        out[k] = {
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "data_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
        }
    return out


def _deserialize_torch_state_dict(encoded: dict[str, Any]) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    for k, spec in encoded.items():
        raw = base64.b64decode(spec["data_b64"])
        arr = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(tuple(spec["shape"])).copy()
        out[k] = torch.from_numpy(arr)
    return out


def _serialize_xgb_booster(model: Any) -> str:
    """Serialize an XGBoost model safely as CPU UBJSON (zero pickle)."""
    try:
        model.set_params(device="cpu")
    except Exception:
        pass
    raw = bytes(model.get_booster().save_raw("ubj"))
    return base64.b64encode(raw).decode("ascii")


def _predict_xgb_ubj(ubj_b64: str, X: np.ndarray) -> np.ndarray:
    import xgboost as xgb

    raw = bytearray(base64.b64decode(ubj_b64))
    booster = xgb.Booster()
    booster.load_model(raw)
    booster.set_param({"device": "cpu"})
    return np.asarray(booster.predict(xgb.DMatrix(X)), dtype=np.float32).reshape(-1)


def detect_compute_device(requested: str = "auto") -> dict[str, Any]:
    """Detect CUDA availability respecting `ADMET_DEVICE_MODE` and caller request."""
    env_mode = os.environ.get("ADMET_DEVICE_MODE", "auto").strip().lower()
    req = (requested or "auto").strip().lower()
    cuda_ok = False
    gpu_name: Optional[str] = None
    try:
        import torch

        if torch.cuda.is_available():
            cuda_ok = True
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        cuda_ok = False

    if env_mode == "cpu" or req == "cpu":
        selected = "cpu"
    elif cuda_ok:
        selected = "cuda"
    else:
        selected = "cpu"

    return {
        "device_selected": selected,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "env_mode": env_mode,
    }


def _featurize_mol(mol: Chem.Mol) -> tuple[np.ndarray, Any]:
    """Return (2057-dim float32 feature vector, RDKit ExplicitBitVect for Tanimoto AD)."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = gen.GetFingerprint(mol)
    bits = np.zeros(2048, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, bits)
    physchem = np.array(
        [
            Descriptors.MolWt(mol) / 500.0,
            Descriptors.MolLogP(mol) / 5.0,
            rdMolDescriptors.CalcTPSA(mol) / 140.0,
            rdMolDescriptors.CalcNumHBD(mol) / 5.0,
            rdMolDescriptors.CalcNumHBA(mol) / 10.0,
            rdMolDescriptors.CalcNumRotatableBonds(mol) / 10.0,
            rdMolDescriptors.CalcNumAromaticRings(mol) / 4.0,
            rdMolDescriptors.CalcFractionCSP3(mol),
            float(QED.qed(mol)),
        ],
        dtype=np.float32,
    )
    physchem = np.nan_to_num(physchem, nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate([bits, physchem], axis=0), fp


def _murcko_scaffold_smiles(mol: Chem.Mol) -> str:
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaf or Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return Chem.MolToSmiles(mol, canonical=True)


def _assign_scaffold_folds(scaffolds: list[str], n_folds: int, seed: int = 42) -> tuple[np.ndarray, bool]:
    """Balanced Bemis-Murcko scaffold fold assignment with deterministic K-fold fallback for single-scaffold series."""
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, scaf in enumerate(scaffolds):
        groups[scaf].append(idx)
    ordered_groups = sorted(groups.values(), key=len, reverse=True)
    if len(ordered_groups) < 2:
        # Single-scaffold congeneric series: fall back to deterministic K-fold split
        k = max(2, min(int(n_folds), len(scaffolds)))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(scaffolds))
        fold_ids = np.zeros(len(scaffolds), dtype=np.int32)
        for rank, idx in enumerate(perm):
            fold_ids[idx] = rank % k
        return fold_ids, True
    k = max(2, min(int(n_folds), len(ordered_groups)))
    fold_sizes = [0] * k
    fold_ids = np.zeros(len(scaffolds), dtype=np.int32)
    for idxs in ordered_groups:
        target_fold = int(np.argmin(fold_sizes))
        for i in idxs:
            fold_ids[i] = target_fold
        fold_sizes[target_fold] += len(idxs)
    return fold_ids, False


def _fit_xgb_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    task: str,
    device: str,
    seed: int,
    n_estimators: int,
    max_depth: int,
) -> tuple[str, str]:
    import xgboost as xgb

    params: dict[str, Any] = {
        "n_estimators": int(n_estimators),
        "max_depth": int(max_depth),
        "learning_rate": 0.08,
        "subsample": 0.85,
        "colsample_bytree": 0.7,
        "tree_method": "hist",
        "random_state": int(seed),
        "n_jobs": 2,
    }
    cls = xgb.XGBClassifier if task == "classification" else xgb.XGBRegressor
    if task == "classification":
        params["eval_metric"] = "logloss"

    if device == "cuda":
        try:
            model = cls(**params, device="cuda")
            model.fit(X_tr, y_tr)
            return _serialize_xgb_booster(model), "cuda"
        except Exception as exc:
            logger.warning("XGBoost CUDA fit failed (%s); falling back to CPU.", exc)

    model = cls(**params, device="cpu")
    model.fit(X_tr, y_tr)
    return _serialize_xgb_booster(model), "cpu"


def _build_chemprop_mpnn(task: str):
    from chemprop import models as cp_models
    from chemprop import nn as cp_nn

    mp = cp_nn.BondMessagePassing(d_h=128, depth=2)
    agg = cp_nn.MeanAggregation()
    ffn = (
        cp_nn.BinaryClassificationFFN(input_dim=128, hidden_dim=64, n_layers=1)
        if task == "classification"
        else cp_nn.RegressionFFN(input_dim=128, hidden_dim=64, n_layers=1)
    )
    return cp_models.MPNN(mp, agg, ffn, batch_norm=False)


def _fit_chemprop_fold(
    train_smiles: list[str],
    y_tr: np.ndarray,
    val_smiles: list[str],
    y_val: np.ndarray,
    task: str,
    device: str,
    epochs: int,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray, str]:
    """Train one Chemprop v2 MPNN fold (with target normalization + fresh-model GPU -> CPU fallback)."""
    import torch
    from chemprop import data as cp_data
    from chemprop import featurizers as cp_feat
    from lightning import pytorch as pl

    torch.manual_seed(seed)
    if task == "regression":
        y_mean = float(np.mean(y_tr))
        y_std = float(np.std(y_tr))
        if not np.isfinite(y_std) or y_std < 1e-6:
            y_std = 1.0
        y_tr_scaled = (y_tr - y_mean) / y_std
        y_val_scaled = (y_val - y_mean) / y_std
    else:
        y_mean = 0.0
        y_std = 1.0
        y_tr_scaled = (y_tr >= 0.5).astype(np.float32)
        y_val_scaled = (y_val >= 0.5).astype(np.float32)

    tr_pts = [cp_data.MoleculeDatapoint.from_smi(s, np.array([float(v)], dtype=np.float32)) for s, v in zip(train_smiles, y_tr_scaled)]
    va_pts = [cp_data.MoleculeDatapoint.from_smi(s, np.array([float(v)], dtype=np.float32)) for s, v in zip(val_smiles, y_val_scaled)]
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    tr_dset = cp_data.MoleculeDataset(tr_pts, featurizer)
    va_dset = cp_data.MoleculeDataset(va_pts, featurizer)
    tr_loader = cp_data.build_dataloader(tr_dset, batch_size=min(32, max(4, len(tr_pts))), shuffle=True, num_workers=0)
    va_loader = cp_data.build_dataloader(va_dset, batch_size=min(64, max(4, len(va_pts))), shuffle=False, num_workers=0)

    mpnn = _build_chemprop_mpnn(task)
    used = "cpu"
    accel = "gpu" if device == "cuda" else "cpu"
    try:
        trainer = pl.Trainer(
            accelerator=accel,
            devices=1,
            max_epochs=max(5, int(epochs)),
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(mpnn, tr_loader)
        used = "cuda" if accel == "gpu" else "cpu"
    except Exception as exc:
        if accel == "gpu":
            logger.warning("Chemprop v2 CUDA fit failed (%s); falling back to fresh CPU model.", exc)
            torch.manual_seed(seed)
            mpnn = _build_chemprop_mpnn(task)
            trainer = pl.Trainer(
                accelerator="cpu",
                devices=1,
                max_epochs=max(5, int(epochs)),
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            trainer.fit(mpnn, tr_loader)
            used = "cpu"
        else:
            raise

    mpnn.eval()
    mpnn.cpu()
    preds_list: list[np.ndarray] = []
    with torch.no_grad():
        for batch in va_loader:
            # Note: Chemprop v2 BinaryClassificationFFN.forward() already applies sigmoid during eval!
            out = mpnn(batch.bmg).detach().cpu().numpy().reshape(-1)
            if task == "regression":
                out = out * y_std + y_mean
            preds_list.append(out)
    val_preds = np.concatenate(preds_list) if preds_list else np.zeros(len(val_smiles), dtype=np.float32)

    return (
        {
            "state_dict": _serialize_torch_state_dict(mpnn.state_dict()),
            "task": task,
            "y_mean": y_mean,
            "y_std": y_std,
        },
        val_preds,
        used,
    )


def _predict_chemprop_fold(fold_state: dict[str, Any], smiles_list: list[str]) -> np.ndarray:
    import torch
    from chemprop import data as cp_data
    from chemprop import featurizers as cp_feat

    task = fold_state["task"]
    y_mean = float(fold_state.get("y_mean", 0.0))
    y_std = float(fold_state.get("y_std", 1.0))
    mpnn = _build_chemprop_mpnn(task)
    mpnn.load_state_dict(_deserialize_torch_state_dict(fold_state["state_dict"]))
    mpnn.eval()

    pts = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles_list]
    dset = cp_data.MoleculeDataset(pts, cp_feat.SimpleMoleculeMolGraphFeaturizer())
    loader = cp_data.build_dataloader(dset, batch_size=min(64, max(1, len(pts))), shuffle=False, num_workers=0)
    preds_list: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            # Note: Chemprop v2 BinaryClassificationFFN.forward() already applies sigmoid during eval!
            out = mpnn(batch.bmg).detach().cpu().numpy().reshape(-1)
            if task == "regression":
                out = out * y_std + y_mean
            preds_list.append(out)
    return np.concatenate(preds_list) if preds_list else np.zeros(len(smiles_list), dtype=np.float32)


def _compute_cv_metrics(y_true: np.ndarray, oof_preds: np.ndarray, task: str) -> dict[str, Optional[float]]:
    if len(y_true) == 0:
        return {}
    if task == "classification":
        y_bin = (y_true >= 0.5).astype(int)
        pred_bin = (oof_preds >= 0.5).astype(int)
        roc = float(roc_auc_score(y_bin, oof_preds)) if len(np.unique(y_bin)) > 1 else None
        pr = float(average_precision_score(y_bin, oof_preds)) if len(np.unique(y_bin)) > 1 else None
        return {
            "roc_auc": round(roc, 4) if roc is not None else None,
            "pr_auc": round(pr, 4) if pr is not None else None,
            "accuracy": round(float(accuracy_score(y_bin, pred_bin)), 4),
            "f1": round(float(f1_score(y_bin, pred_bin, zero_division=0)), 4),
        }
    rho, _ = spearmanr(y_true, oof_preds) if len(y_true) >= 2 else (np.nan, np.nan)
    return {
        "r2": round(float(r2_score(y_true, oof_preds)), 4) if len(y_true) >= 2 else None,
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, oof_preds))), 4),
        "mae": round(float(mean_absolute_error(y_true, oof_preds)), 4),
        "spearman_r": round(float(rho), 4) if np.isfinite(rho) else None,
    }


def train_sar_model(
    dataset: list[dict[str, Any]],
    *,
    task: str = "regression",
    model_type: str = "xgboost",
    n_folds: int = 5,
    device: str = "auto",
    seed: int = 42,
    n_estimators: int = 120,
    max_depth: int = 4,
    epochs: int = 15,
    target_name: str = "activity",
) -> dict[str, Any]:
    """Train a scaffold-CV ensemble SAR model (XGBoost or Chemprop v2) and serialize safe JSON+UBJSON bundle."""
    task = (task or "regression").lower()
    model_type = (model_type or "xgboost").lower()
    if task not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'.")
    if model_type not in ("xgboost", "chemprop"):
        raise ValueError("model_type must be 'xgboost' or 'chemprop'.")

    valid_ids: list[str] = []
    valid_smiles: list[str] = []
    scaffolds: list[str] = []
    feats: list[np.ndarray] = []
    train_fps_bitstr: list[str] = []
    y_vals: list[float] = []
    invalid: list[str] = []

    for idx, row in enumerate(dataset):
        smi = (row.get("smiles") or "").strip()
        val = row.get("y") if row.get("y") is not None else row.get("activity")
        if not smi or val is None:
            invalid.append(smi or "<missing>")
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            invalid.append(smi)
            continue
        try:
            fv = float(val)
            if not np.isfinite(fv):
                raise ValueError
        except Exception:
            invalid.append(smi)
            continue
        can = Chem.MolToSmiles(mol, canonical=True)
        vec, fp = _featurize_mol(mol)
        valid_ids.append(str(row.get("id") or f"mol_{idx + 1}"))
        valid_smiles.append(can)
        scaffolds.append(_murcko_scaffold_smiles(mol))
        feats.append(vec)
        train_fps_bitstr.append(fp.ToBitString())
        y_vals.append(fv)

    if len(valid_smiles) < 6:
        raise ValueError(f"Need at least 6 valid labeled compounds for scaffold CV (got {len(valid_smiles)}).")

    X = np.stack(feats, axis=0)
    y = np.asarray(y_vals, dtype=np.float32)
    unique_scaffolds = len(set(scaffolds))
    fold_ids, used_random_fallback = _assign_scaffold_folds(scaffolds, int(n_folds), seed=seed)
    actual_folds = int(len(np.unique(fold_ids)))

    warnings: list[str] = []
    if used_random_fallback:
        warnings.append(
            "Dataset contains only 1 unique Murcko scaffold; fell back to deterministic K-fold CV."
        )

    dev_info = detect_compute_device(device)
    target_device = dev_info["device_selected"]
    used_devices: set[str] = set()

    oof_preds = np.full(len(valid_smiles), np.nan, dtype=np.float32)
    oof_valid = np.zeros(len(valid_smiles), dtype=bool)
    fold_models: list[Any] = []

    for f in range(actual_folds):
        val_mask = fold_ids == f
        tr_mask = ~val_mask
        if not np.any(val_mask) or not np.any(tr_mask):
            continue
        y_tr_bin = (y[tr_mask] >= 0.5).astype(int) if task == "classification" else None
        if task == "classification" and y_tr_bin is not None and len(np.unique(y_tr_bin)) < 2:
            warnings.append(f"Skipped fold {f}: single class in training split.")
            continue
        if model_type == "xgboost":
            y_tr = y_tr_bin if task == "classification" else y[tr_mask]
            ubj_b64, used = _fit_xgb_fold(
                X[tr_mask], y_tr, task, target_device, seed + f, n_estimators, max_depth
            )
            used_devices.add(used)
            oof_preds[val_mask] = _predict_xgb_ubj(ubj_b64, X[val_mask])
            oof_valid[val_mask] = True
            fold_models.append(ubj_b64)
        else:
            tr_smi = [valid_smiles[i] for i in np.where(tr_mask)[0]]
            va_smi = [valid_smiles[i] for i in np.where(val_mask)[0]]
            fold_state, va_pred, used = _fit_chemprop_fold(
                tr_smi, y[tr_mask], va_smi, y[val_mask], task, target_device, epochs, seed + f
            )
            used_devices.add(used)
            oof_preds[val_mask] = va_pred
            oof_valid[val_mask] = True
            fold_models.append(fold_state)

    if not fold_models:
        raise ValueError("No valid cross-validation folds could be trained (check label balance).")

    cv_metrics = _compute_cv_metrics(y[oof_valid], oof_preds[oof_valid], task)
    device_used = "cuda" if "cuda" in used_devices else "cpu"

    oof_rows = [
        {
            "id": valid_ids[i],
            "smiles": valid_smiles[i],
            "y_true": round(float(y[i]), 4),
            "oof_prediction": round(float(oof_preds[i]), 4) if oof_valid[i] and np.isfinite(oof_preds[i]) else None,
        }
        for i in range(len(valid_smiles))
    ]

    bundle = {
        "version": 2,
        "format": "safe_json_v2",
        "model_type": model_type,
        "task": task,
        "target_name": target_name,
        "n_folds": len(fold_models),
        "device_used": device_used,
        "cv_metrics": cv_metrics,
        "fold_models": fold_models,
        "train_fps_binary": train_fps_bitstr,
    }
    raw_bytes = gzip.compress(json.dumps(bundle).encode("utf-8"))
    bundle_b64 = base64.b64encode(raw_bytes).decode("ascii")

    return {
        "success": True,
        "model_type": model_type,
        "task": task,
        "target_name": target_name,
        "device_used": device_used,
        "cuda_available": dev_info["cuda_available"],
        "num_samples": len(valid_smiles),
        "num_scaffolds": unique_scaffolds,
        "n_folds": len(fold_models),
        "cv_strategy": "random_kfold_fallback" if used_random_fallback else "murcko_scaffold",
        "warnings": warnings,
        "invalid_smiles": invalid,
        "cv_metrics": cv_metrics,
        "oof_predictions": oof_rows,
        "model_bundle_base64": bundle_b64,
    }


def predict_sar_model(
    model_bundle_base64: str,
    candidates: list[dict[str, Any]],
    ood_threshold: float = OOD_TANIMOTO_FLOOR,
) -> dict[str, Any]:
    """Predict activities + epistemic uncertainty (ensemble std) + applicability domain."""
    try:
        compressed = base64.b64decode(model_bundle_base64)
        raw_json = _safe_gzip_decompress(compressed)
        bundle = json.loads(raw_json.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted SAR model bundle: {exc}") from exc

    if not isinstance(bundle, dict) or bundle.get("format") != "safe_json_v2":
        raise ValueError("Unsupported SAR model bundle format (retrain with safe_json_v2).")

    model_type = bundle["model_type"]
    task = bundle["task"]
    fold_models = bundle["fold_models"]
    train_fps = [
        DataStructs.CreateFromBitString(b)
        for b in bundle["train_fps_binary"]
        if isinstance(b, str)
    ]

    valid_idx: list[int] = []
    valid_smiles: list[str] = []
    valid_ids: list[str] = []
    feats: list[np.ndarray] = []
    max_tanimotos: list[float] = []
    invalid: list[str] = []

    for i, c in enumerate(candidates):
        smi = (c.get("smiles") or "").strip()
        cid = str(c.get("id") or f"cand_{i + 1}")
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            invalid.append(smi or cid)
            continue
        vec, fp = _featurize_mol(mol)
        sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps) if train_fps else [0.0]
        valid_idx.append(i)
        valid_ids.append(cid)
        valid_smiles.append(Chem.MolToSmiles(mol, canonical=True))
        feats.append(vec)
        max_tanimotos.append(float(max(sims)) if sims else 0.0)

    if not valid_smiles:
        return {
            "success": True,
            "model_type": model_type,
            "task": task,
            "target_name": bundle.get("target_name", "activity"),
            "device_used": bundle.get("device_used", "cpu"),
            "predictions": [],
            "invalid_smiles": invalid,
        }

    X = np.stack(feats, axis=0)
    per_fold: list[np.ndarray] = []
    for mdl in fold_models:
        if model_type == "xgboost":
            per_fold.append(_predict_xgb_ubj(mdl, X))
        else:
            per_fold.append(_predict_chemprop_fold(mdl, valid_smiles))

    stack = np.stack(per_fold, axis=0)  # (n_folds, N)
    means = stack.mean(axis=0)
    stds = stack.std(axis=0)

    predictions: list[dict[str, Any]] = []
    for cid, smi, mu, sd, max_sim in zip(valid_ids, valid_smiles, means, stds, max_tanimotos):
        predictions.append(
            {
                "id": cid,
                "smiles": smi,
                "prediction": round(float(mu), 4),
                "epistemic_std": round(float(sd), 4),
                "max_train_tanimoto": round(float(max_sim), 4),
                "out_of_domain": bool(max_sim < float(ood_threshold)),
            }
        )
    predictions.sort(key=lambda r: r["prediction"], reverse=True)

    return {
        "success": True,
        "model_type": model_type,
        "task": task,
        "target_name": bundle.get("target_name", "activity"),
        "device_used": bundle.get("device_used", "cpu"),
        "cv_metrics": bundle.get("cv_metrics", {}),
        "predictions": predictions,
        "invalid_smiles": invalid,
    }
