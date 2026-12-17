# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Morgan-fingerprint k-NN SAR scoring against a labeled active/inactive set.

Implements the ``ligand-nn`` method from ``benchmarks/paralog/methods/ligand.py``
as an HTTP-ready RDKit service primitive:

1. **Leave-one-out (LOO) cross-validation on the labeled reference set:**
   Every labeled molecule is scored with itself *and any canonical-SMILES
   duplicate* held out of the reference pool so Tanimoto 1.0 self-matches can
   never manufacture an artificial ROC-AUC.
2. **Candidate ranking:**
   Query molecules are scored by ``mean_top_k_active - mean_top_k_inactive``
   (oriented so **higher = more active-like**, in ``[-1, +1]``) when both
   actives and inactives are present, or ``mean_top_k_active`` (in ``[0, 1]``)
   when only actives are provided.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

logger = logging.getLogger(__name__)
RDLogger.DisableLog("rdApp.error")

MAX_LABELED = 4096
MAX_CANDIDATES = 2048
DEFAULT_RADIUS = 2
DEFAULT_FP_SIZE = 2048
DEFAULT_K = 1


def _top_k_mean(similarities: list[float], k: int) -> float:
    if not similarities:
        return 0.0
    if k <= 1:
        return float(max(similarities))
    ordered = sorted(similarities, reverse=True)[:k]
    return float(sum(ordered) / len(ordered))


def score_against_labeled(
    labeled: list[dict[str, Any]],
    candidates: Optional[list[dict[str, Any]]] = None,
    *,
    k: int = DEFAULT_K,
    radius: int = DEFAULT_RADIUS,
    fp_size: int = DEFAULT_FP_SIZE,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Compute LOO reference scores and query candidate SAR scores."""
    if not labeled:
        return None, "At least one labeled active molecule is required."
    if len(labeled) > MAX_LABELED:
        return None, f"Too many labeled molecules ({len(labeled)} > {MAX_LABELED})."
    candidates = candidates or []
    if len(candidates) > MAX_CANDIDATES:
        return (
            None,
            f"Too many candidate molecules ({len(candidates)} > {MAX_CANDIDATES}).",
        )
    if k < 1 or k > 50:
        return None, f"k must be between 1 and 50, got {k}."
    if radius < 1 or radius > 4:
        return None, f"radius must be between 1 and 4, got {radius}."
    if fp_size not in (512, 1024, 2048, 4096):
        return None, f"fp_size must be one of 512, 1024, 2048, 4096; got {fp_size}."

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=fp_size
    )

    parsed_labeled: list[dict[str, Any]] = []
    invalid_labeled: list[dict[str, str]] = []
    for idx, entry in enumerate(labeled):
        raw_smi = str(entry.get("smiles") or "").strip()
        mol_id = str(entry.get("id") or f"ref_{idx + 1}")
        active = bool(entry.get("active", True))
        mol = Chem.MolFromSmiles(raw_smi) if raw_smi else None
        if mol is None:
            invalid_labeled.append(
                {"id": mol_id, "smiles": raw_smi, "error": "unparseable SMILES"}
            )
            continue
        can_smi = Chem.MolToSmiles(mol)
        parsed_labeled.append(
            {
                "id": mol_id,
                "smiles": can_smi,
                "input_smiles": raw_smi,
                "active": active,
                "fp": generator.GetFingerprint(mol),
            }
        )

    pos_indices = [i for i, row in enumerate(parsed_labeled) if row["active"]]
    neg_indices = [i for i, row in enumerate(parsed_labeled) if not row["active"]]

    if not pos_indices:
        return (
            None,
            "No valid active molecules in labeled set after SMILES parsing.",
        )

    has_both_classes = bool(pos_indices and neg_indices)
    mode = "differential_knn" if has_both_classes else "active_similarity_knn"

    # 1. Leave-one-out scores across the labeled set (only meaningful when both classes exist).
    loo_results: list[dict[str, Any]] = []
    if has_both_classes:
        for i, row in enumerate(parsed_labeled):
            target_can = row["smiles"]
            # Hold out both index i AND any identical canonical SMILES in the pool
            pos_pool = [
                j
                for j in pos_indices
                if j != i and parsed_labeled[j]["smiles"] != target_can
            ]
            neg_pool = [
                j
                for j in neg_indices
                if j != i and parsed_labeled[j]["smiles"] != target_can
            ]
            if not pos_pool or not neg_pool:
                loo_results.append(
                    {
                        "id": row["id"],
                        "smiles": target_can,
                        "active": row["active"],
                        "loo_score": None,
                        "max_active_tanimoto": None,
                        "max_inactive_tanimoto": None,
                    }
                )
                continue

            pos_sims = list(
                DataStructs.BulkTanimotoSimilarity(
                    row["fp"], [parsed_labeled[j]["fp"] for j in pos_pool]
                )
            )
            neg_sims = list(
                DataStructs.BulkTanimotoSimilarity(
                    row["fp"], [parsed_labeled[j]["fp"] for j in neg_pool]
                )
            )
            best_pos_rel = max(range(len(pos_sims)), key=pos_sims.__getitem__)
            best_neg_rel = max(range(len(neg_sims)), key=neg_sims.__getitem__)

            pos_k = _top_k_mean(pos_sims, k)
            neg_k = _top_k_mean(neg_sims, k)
            loo_results.append(
                {
                    "id": row["id"],
                    "smiles": target_can,
                    "active": row["active"],
                    "loo_score": round(pos_k - neg_k, 6),
                    "max_active_tanimoto": round(float(pos_sims[best_pos_rel]), 4),
                    "max_inactive_tanimoto": round(float(neg_sims[best_neg_rel]), 4),
                    "nearest_active_id": parsed_labeled[pos_pool[best_pos_rel]]["id"],
                    "nearest_inactive_id": parsed_labeled[neg_pool[best_neg_rel]]["id"],
                }
            )

    # Lookup map of canonical SMILES -> labeled status
    known_by_canonical: dict[str, dict[str, Any]] = {}
    for row in parsed_labeled:
        known_by_canonical.setdefault(
            row["smiles"], {"id": row["id"], "active": row["active"]}
        )

    pos_fps = [parsed_labeled[j]["fp"] for j in pos_indices]
    neg_fps = [parsed_labeled[j]["fp"] for j in neg_indices]

    # 2. Score query candidates
    candidate_results: list[dict[str, Any]] = []
    invalid_candidates: list[dict[str, str]] = []
    for idx, entry in enumerate(candidates):
        raw_smi = str(entry.get("smiles") or "").strip()
        cand_id = str(entry.get("id") or f"cand_{idx + 1}")
        mol = Chem.MolFromSmiles(raw_smi) if raw_smi else None
        if mol is None:
            invalid_candidates.append(
                {"id": cand_id, "smiles": raw_smi, "error": "unparseable SMILES"}
            )
            continue

        can_smi = Chem.MolToSmiles(mol)
        fp = generator.GetFingerprint(mol)

        pos_sims = list(DataStructs.BulkTanimotoSimilarity(fp, pos_fps))
        best_pos_idx = max(range(len(pos_sims)), key=pos_sims.__getitem__)
        max_pos = float(pos_sims[best_pos_idx])
        nearest_pos = parsed_labeled[pos_indices[best_pos_idx]]
        pos_k = _top_k_mean(pos_sims, k)

        if has_both_classes:
            neg_sims = list(DataStructs.BulkTanimotoSimilarity(fp, neg_fps))
            best_neg_idx = max(range(len(neg_sims)), key=neg_sims.__getitem__)
            max_neg: Optional[float] = round(float(neg_sims[best_neg_idx]), 4)
            nearest_neg_id: Optional[str] = parsed_labeled[neg_indices[best_neg_idx]][
                "id"
            ]
            neg_k = _top_k_mean(neg_sims, k)
            sar_score = round(pos_k - neg_k, 6)
        else:
            max_neg = None
            nearest_neg_id = None
            sar_score = round(pos_k, 6)

        known = known_by_canonical.get(can_smi)
        candidate_results.append(
            {
                "id": cand_id,
                "smiles": can_smi,
                "input_smiles": raw_smi,
                "sar_score": sar_score,
                "max_active_tanimoto": round(max_pos, 4),
                "max_inactive_tanimoto": max_neg,
                "nearest_active_id": nearest_pos["id"],
                "nearest_active_smiles": nearest_pos["smiles"],
                "nearest_inactive_id": nearest_neg_id,
                "in_labeled_set": known is not None,
                "known_active": known["active"] if known is not None else None,
            }
        )

    candidate_results.sort(
        key=lambda r: (-r["sar_score"], -r["max_active_tanimoto"], r["smiles"])
    )

    return (
        {
            "mode": mode,
            "k": k,
            "radius": radius,
            "fp_size": fp_size,
            "num_labeled_valid": len(parsed_labeled),
            "num_actives": len(pos_indices),
            "num_inactives": len(neg_indices),
            "invalid_labeled": invalid_labeled,
            "loo_results": loo_results,
            "candidate_results": candidate_results,
            "invalid_candidates": invalid_candidates,
        },
        None,
    )
