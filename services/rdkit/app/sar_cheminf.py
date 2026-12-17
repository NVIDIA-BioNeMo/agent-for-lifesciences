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

"""Pure-CPU cheminformatics SAR analysis in services/rdkit (zero PyTorch).

Provides:
  - Matched Molecular Pair Analysis (`mmp_analyze`) via RDKit `rdMMPA`
  - R-Group Decomposition (`rgroup_decompose`) via RDKit `rdRGroupDecomposition` + auto-MCS
  - Chemical Diversity Selection (`select_diverse_compounds`) via Butina clustering & MaxMinPicker
  - Colloidal Aggregator Risk Alerts (`check_aggregators`) inspired by Shoichet Aggregation Advisor
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Optional

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFMCS, rdFingerprintGenerator, rdMMPA, rdMolDescriptors, rdRGroupDecomposition
from rdkit.ML.Cluster import Butina
from rdkit.SimDivFilters import MaxMinPicker

logger = logging.getLogger(__name__)

# Curated reference set of canonical known Shoichet / Literature colloidal aggregators
# (public domain literature examples: Irwin et al. 2015 J. Med. Chem., Feng & Shoichet 2006)
_KNOWN_AGGREGATORS: list[tuple[str, str]] = [
    ("quercetin", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"),
    ("curcumin", "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O"),
    ("rottlerin", "CC(=O)c1c(O)c(C)c(O)c(Cc2c(O)c(C(=O)/C=C/c3ccccc3)c(O)c3oc(C)(C)C=Cc23)c1O"),
    ("miconazole", "Clc1ccc(COC(Cn2ccnc2)c2ccc(Cl)cc2Cl)c(Cl)c1"),
    ("clotrimazole", "Clc1ccccc1C(c1ccccc1)(c1ccccc1)n1ccnc1"),
    ("econazole", "Clc1ccc(COC(Cn2ccnc2)c2ccc(Cl)cc2Cl)cc1"),
    ("nicardipine", "COC(=O)C1=C(C)NC(C)=C(C(=O)OCCN(C)Cc2ccccc2)C1c1cccc([N+](=O)[O-])c1"),
    ("congo_red_core", "Nc1ccc(-c2ccc(/N=N/c3ccccc3)cc2)cc1"),
    ("rhodanine_benzylidene", "O=C1NC(=S)S/C1=C\\c1ccccc1"),
    ("tetraiodophenolphthalein", "O=C1OC(c2cc(I)c(O)c(I)c2)(c2cc(I)c(O)c(I)c2)c2ccccc21"),
    ("loperamide_core", "CN(C)C(=O)C(CCN1CCC(O)(c2ccc(Cl)cc2)CC1)(c1ccccc1)c1ccccc1"),
    ("tamoxifen", "CC/C(=C(\\c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1"),
]

_AGGREGATOR_SMARTS: list[tuple[str, str]] = [
    ("rhodanine_ene", "O=C1NC(=S)SC1=C"),
    ("quinone", "O=C1C=CC(=O)C=C1"),
    ("catechol_polyphenol", "c1cc([OX2H])c([OX2H])cc1"),
    ("azo_dye", "[c]N=N[c]"),
    ("polyhalogenated_biaryl", "c1([Cl,Br,I])cc([Cl,Br,I])ccc1-c2ccccc2"),
    ("michael_curcuminoid", "O=C/C=C/c1ccccc1"),
]

_AGG_FPS: Optional[list[tuple[str, Any]]] = None
_AGG_PATS: Optional[list[tuple[str, Chem.Mol]]] = None


def _get_agg_refs() -> tuple[list[tuple[str, Any]], list[tuple[str, Chem.Mol]]]:
    global _AGG_FPS, _AGG_PATS
    if _AGG_FPS is None:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        _AGG_FPS = []
        for name, smi in _KNOWN_AGGREGATORS:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                _AGG_FPS.append((name, gen.GetFingerprint(m)))
    if _AGG_PATS is None:
        _AGG_PATS = []
        for name, smarts in _AGGREGATOR_SMARTS:
            p = Chem.MolFromSmarts(smarts)
            if p is not None:
                _AGG_PATS.append((name, p))
    return _AGG_FPS, _AGG_PATS


def check_aggregators(smiles_list: list[str], sim_threshold: float = 0.65) -> dict[str, Any]:
    """Evaluate colloidal aggregation risk (Shoichet Aggregation Advisor heuristics + known-aggregator Tanimoto)."""
    agg_fps, agg_pats = _get_agg_refs()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    results: list[dict[str, Any]] = []
    invalid: list[str] = []

    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            invalid.append(smi)
            continue
        fp = gen.GetFingerprint(mol)
        best_sim = 0.0
        best_ref = None
        for name, ref_fp in agg_fps:
            sim = float(DataStructs.TanimotoSimilarity(fp, ref_fp))
            if sim > best_sim:
                best_sim = sim
                best_ref = name

        matched_alerts = [name for name, pat in agg_pats if mol.HasSubstructMatch(pat)]
        logp = float(Descriptors.MolLogP(mol))
        arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
        mw = float(Descriptors.MolWt(mol))

        reasons: list[str] = []
        if best_sim >= sim_threshold:
            reasons.append(f"Tanimoto={best_sim:.2f} to known aggregator '{best_ref}'")
        if matched_alerts:
            reasons.append(f"aggregator motif(s): {', '.join(matched_alerts)}")
        lipophilic_polyarom = logp >= 3.5 and arom_rings >= 3
        if lipophilic_polyarom:
            reasons.append(f"high lipophilicity + polyaromatic (cLogP={logp:.2f}, arom_rings={arom_rings})")

        high_sim_cut = max(float(sim_threshold), 0.75)
        mod_sim_cut = min(float(sim_threshold) * 0.8, 0.50)
        if best_sim >= high_sim_cut or (best_sim >= sim_threshold and logp >= 3.0) or (matched_alerts and logp >= 3.0):
            risk = "high"
        elif best_sim >= mod_sim_cut or matched_alerts or lipophilic_polyarom:
            risk = "moderate"
        else:
            risk = "low"

        results.append(
            {
                "index": idx,
                "smiles": Chem.MolToSmiles(mol, canonical=True),
                "risk": risk,
                "max_aggregator_tanimoto": round(best_sim, 4),
                "nearest_known_aggregator": best_ref,
                "matched_motifs": matched_alerts,
                "clogp": round(logp, 2),
                "aromatic_rings": arom_rings,
                "mw": round(mw, 1),
                "reasons": reasons,
            }
        )

    return {
        "success": True,
        "num_evaluated": len(results),
        "high_risk_count": sum(1 for r in results if r["risk"] == "high"),
        "moderate_risk_count": sum(1 for r in results if r["risk"] == "moderate"),
        "results": results,
        "invalid_smiles": invalid,
    }


def mmp_analyze(
    compounds: list[dict[str, Any]],
    *,
    max_cuts: int = 1,
    min_pairs: int = 1,
    activity_cliff_delta: float = 1.5,
    max_transforms: int = 50,
) -> dict[str, Any]:
    """Matched Molecular Pair Analysis using RDKit `rdMMPA.FragmentMol`."""
    parsed: list[dict[str, Any]] = []
    invalid: list[str] = []
    for idx, c in enumerate(compounds):
        smi = (c.get("smiles") or "").strip()
        val = c.get("activity") if c.get("activity") is not None else c.get("y")
        cid = str(c.get("id") or f"cmpd_{idx + 1}")
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None or val is None:
            invalid.append(smi or cid)
            continue
        try:
            fval = float(val)
            if not np.isfinite(fval):
                raise ValueError
        except (TypeError, ValueError):
            invalid.append(smi or cid)
            continue
        parsed.append({"id": cid, "smiles": Chem.MolToSmiles(mol, canonical=True), "mol": mol, "activity": fval})

    if len(parsed) < 2:
        raise ValueError("Need at least 2 valid compounds with activity values for MMP analysis.")

    # Index by constant core -> list of (variable_rgroup, compound_entry)
    core_index: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for entry in parsed:
        # FragmentMol returns list of (core, sidechains) tuples; include single-cut substituent swaps
        frags = rdMMPA.FragmentMol(entry["mol"], maxCuts=max(1, min(int(max_cuts), 2)), resultsAsMols=False)
        seen_for_mol: set[tuple[str, str]] = set()
        for f1, f2 in frags:
            # For single cuts (maxCuts=1), RDKit returns ("", "fragA.fragB");
            # for 2-cuts it returns ("core", "sideA.sideB").
            pairs_to_index: list[tuple[str, str]] = []
            if not f1 and f2 and "." in f2:
                parts = f2.split(".")
                if len(parts) == 2:
                    pairs_to_index.extend([(parts[0], parts[1]), (parts[1], parts[0])])
            elif f1 and f2:
                pairs_to_index.extend([(f1, f2), (f2, f1)])
            for core, var in pairs_to_index:
                if "." in var and max_cuts == 1:
                    continue
                key = (core, var)
                if key not in seen_for_mol:
                    seen_for_mol.add(key)
                    core_index[core].append((var, entry))

    # Canonicalize pair orientation by structural substituent string (var_a < var_b)
    # so positive and negative deltas for the SAME chemical transform aggregate together
    # without sign-folding bias!
    transforms: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_pairs: set[tuple[str, str, str, str]] = set()

    for core, items in core_index.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            var_a, ca = items[i]
            for j in range(i + 1, len(items)):
                var_b, cb = items[j]
                if ca["id"] == cb["id"] or var_a == var_b:
                    continue
                if var_a < var_b:
                    lhs, rhs, a_from, a_to = var_a, var_b, ca, cb
                else:
                    lhs, rhs, a_from, a_to = var_b, var_a, cb, ca
                pair_key = (lhs, rhs, a_from["id"], a_to["id"])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                delta = a_to["activity"] - a_from["activity"]
                transforms[(lhs, rhs)].append(
                    {
                        "from_id": a_from["id"],
                        "to_id": a_to["id"],
                        "from_smiles": a_from["smiles"],
                        "to_smiles": a_to["smiles"],
                        "from_activity": round(a_from["activity"], 3),
                        "to_activity": round(a_to["activity"], 3),
                        "delta": round(delta, 4),
                        "core": core,
                    }
                )

    transform_rows: list[dict[str, Any]] = []
    cliffs: list[dict[str, Any]] = []
    for (lhs, rhs), pair_list in transforms.items():
        if len(pair_list) < int(min_pairs):
            continue
        deltas = np.array([p["delta"] for p in pair_list], dtype=np.float64)
        mean_d = float(np.mean(deltas))
        # Present transform in the activity-increasing direction on average, while flipping ALL
        # constituent pairs uniformly so signed mean/median/std reflect true consistency.
        if mean_d < 0:
            rule = f"{rhs} >> {lhs}"
            oriented_pairs = [
                {
                    "from_id": p["to_id"],
                    "to_id": p["from_id"],
                    "from_smiles": p["to_smiles"],
                    "to_smiles": p["from_smiles"],
                    "from_activity": p["to_activity"],
                    "to_activity": p["from_activity"],
                    "delta": round(-p["delta"], 4),
                    "core": p["core"],
                }
                for p in pair_list
            ]
            deltas = -deltas
        else:
            rule = f"{lhs} >> {rhs}"
            oriented_pairs = pair_list
        row = {
            "transform": rule,
            "count": len(oriented_pairs),
            "mean_delta": round(float(np.mean(deltas)), 4),
            "median_delta": round(float(np.median(deltas)), 4),
            "std_delta": round(float(np.std(deltas)), 4),
            "examples": oriented_pairs[:3],
        }
        transform_rows.append(row)
        for p in oriented_pairs:
            if abs(p["delta"]) >= float(activity_cliff_delta):
                cliffs.append({"transform": rule, **p})

    transform_rows.sort(key=lambda r: (r["count"], abs(r["mean_delta"])), reverse=True)
    cliffs.sort(key=lambda c: abs(c["delta"]), reverse=True)

    return {
        "success": True,
        "num_compounds": len(parsed),
        "num_transforms": len(transform_rows),
        "num_activity_cliffs": len(cliffs),
        "transforms": transform_rows[: int(max_transforms)],
        "activity_cliffs": cliffs[:25],
        "invalid_smiles": invalid,
    }


def rgroup_decompose(
    compounds: list[dict[str, Any]],
    *,
    core_smarts: Optional[str] = None,
) -> dict[str, Any]:
    """R-group decomposition using RDKit `rdRGroupDecomposition` (explicit core or auto-MCS)."""
    mols: list[Chem.Mol] = []
    meta: list[dict[str, Any]] = []
    invalid: list[str] = []

    for idx, c in enumerate(compounds):
        smi = (c.get("smiles") or "").strip()
        cid = str(c.get("id") or f"cmpd_{idx + 1}")
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            invalid.append(smi or cid)
            continue
        mols.append(mol)
        meta.append(
            {
                "id": cid,
                "smiles": Chem.MolToSmiles(mol, canonical=True),
                "activity": c.get("activity") if c.get("activity") is not None else c.get("y"),
            }
        )

    if len(mols) < 2:
        raise ValueError("Need at least 2 valid molecules for R-group decomposition.")

    if core_smarts:
        # Try SMILES first when input has no SMARTS query operators so Kekule cores (e.g. C1=CC=CC=C1) match aromatics!
        has_smarts_ops = any(tok in core_smarts for tok in ("[#", ";", ",", "!", "~", "&", "$(", "*:", "a", "A"))
        if has_smarts_ops:
            core_mol = Chem.MolFromSmarts(core_smarts) or Chem.MolFromSmiles(core_smarts)
        else:
            core_mol = Chem.MolFromSmiles(core_smarts) or Chem.MolFromSmarts(core_smarts)
        if core_mol is None:
            raise ValueError(f"Invalid core_smarts: {core_smarts}")
        resolved_core = core_smarts
    else:
        mcs = rdFMCS.FindMCS(
            mols,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            timeout=10,
        )
        if mcs.numAtoms < 3 or not mcs.smartsString:
            # Retry at 80% threshold so one outlier compound doesn't prevent scaffold decomposition
            mcs = rdFMCS.FindMCS(
                mols,
                threshold=0.8,
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                timeout=10,
            )
        if mcs.numAtoms < 3 or not mcs.smartsString:
            raise ValueError("Could not find a shared scaffold core (MCS < 3 atoms); supply explicit core_smarts.")
        resolved_core = mcs.smartsString
        core_mol = Chem.MolFromSmarts(resolved_core)

    params = rdRGroupDecomposition.RGroupDecompositionParameters()
    params.removeHydrogensPostMatch = True
    rgd = rdRGroupDecomposition.RGroupDecomposition(core_mol, params)
    matched_indices: list[int] = []
    unmatched: list[dict[str, Any]] = []
    for i, mol in enumerate(mols):
        idx_res = rgd.Add(mol)
        if idx_res >= 0:
            matched_indices.append(i)
        else:
            unmatched.append(meta[i])
    rgd.Process()

    raw_rows = rgd.GetRGroupsAsRows(asSmiles=True)

    def _r_sort_key(col: str) -> tuple[int, str]:
        suffix = col[1:]
        return (int(suffix), col) if suffix.isdigit() else (10**9, col)

    rgroup_cols = sorted({k for row in raw_rows for k in row.keys() if k.startswith("R")}, key=_r_sort_key)

    table: list[dict[str, Any]] = []
    position_stats: dict[str, dict[str, list[float]]] = {col: defaultdict(list) for col in rgroup_cols}
    for orig_idx, rrow in zip(matched_indices, raw_rows):
        entry = {
            **meta[orig_idx],
            "Core": rrow.get("Core", ""),
            **{col: rrow.get(col, "") for col in rgroup_cols},
        }
        table.append(entry)
        act = entry.get("activity")
        if act is not None:
            for col in rgroup_cols:
                position_stats[col][entry[col]].append(float(act))

    rgroup_summary: dict[str, list[dict[str, Any]]] = {}
    for col in rgroup_cols:
        col_list = [
            {
                "substituent": sub,
                "count": len(vals),
                "mean_activity": round(float(np.mean(vals)), 3),
            }
            for sub, vals in position_stats[col].items()
        ]
        col_list.sort(key=lambda r: r["mean_activity"], reverse=True)
        rgroup_summary[col] = col_list

    return {
        "success": True,
        "core_smarts": resolved_core,
        "rgroup_columns": rgroup_cols,
        "num_matched": len(table),
        "num_unmatched": len(unmatched),
        "table": table,
        "rgroup_summary": rgroup_summary,
        "unmatched": unmatched,
        "invalid_smiles": invalid,
    }


def select_diverse_compounds(
    compounds: list[dict[str, Any]],
    *,
    n_pick: int = 20,
    method: str = "maxmin",
    butina_cutoff: float = 0.4,
    seed_smiles: Optional[list[str]] = None,
    max_per_scaffold: Optional[int] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Select chemically diverse compounds via MaxMinPicker or Butina clustering with optional Murcko scaffold cap."""
    from rdkit.Chem.Scaffolds import MurckoScaffold

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    valid: list[dict[str, Any]] = []
    fps: list[Any] = []
    scaffolds: list[str] = []
    invalid: list[str] = []

    for idx, c in enumerate(compounds):
        smi = (c.get("smiles") or "").strip()
        cid = str(c.get("id") or f"cmpd_{idx + 1}")
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            invalid.append(smi or cid)
            continue
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or Chem.MolToSmiles(mol, canonical=True)
        valid.append({**c, "id": cid, "smiles": Chem.MolToSmiles(mol, canonical=True), "murcko_scaffold": scaf})
        fps.append(gen.GetFingerprint(mol))
        scaffolds.append(scaf)

    if not valid:
        raise ValueError("No valid compounds provided for diversity selection.")

    n_total = len(valid)
    k = max(1, min(int(n_pick), n_total))
    method = (method or "maxmin").lower()
    if method not in ("maxmin", "butina"):
        raise ValueError(f"Unsupported diversity method '{method}'. Use 'maxmin' or 'butina'.")
    cap = int(max_per_scaffold) if max_per_scaffold is not None and int(max_per_scaffold) > 0 else None

    if method == "butina":
        # Condensed distance list (1 - Tanimoto) for Butina.ClusterData
        dists: list[float] = []
        for i in range(1, n_total):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            dists.extend(1.0 - float(s) for s in sims)
        clusters = Butina.ClusterData(dists, n_total, float(butina_cutoff), isDistData=True)
        selected: list[dict[str, Any]] = []
        scaf_counts: dict[str, int] = defaultdict(int)
        cluster_summary: list[dict[str, Any]] = []
        for cid_idx, members in enumerate(clusters):
            # Prefer highest-activity/score member when scores are present; fall back to cluster centroid
            def _member_score(m_idx: int) -> tuple[int, float]:
                item = valid[m_idx]
                for key in ("activity", "score", "y", "prediction"):
                    v = item.get(key)
                    if v is not None:
                        try:
                            fv = float(v)
                            if np.isfinite(fv):
                                return (1, fv)
                        except (TypeError, ValueError):
                            pass
                return (0, 0.0)

            ordered_members = sorted(members, key=_member_score, reverse=True)
            centroid_idx = members[0]
            cluster_summary.append({"cluster_id": cid_idx + 1, "size": len(members), "centroid_id": valid[centroid_idx]["id"]})
            if len(selected) < k:
                chosen_idx = None
                for cand_idx in ordered_members:
                    sc = scaffolds[cand_idx]
                    if cap is None or scaf_counts[sc] < cap:
                        chosen_idx = cand_idx
                        break
                if chosen_idx is None:
                    continue
                scaf_counts[scaffolds[chosen_idx]] += 1
                selected.append(
                    {
                        **valid[chosen_idx],
                        "cluster_id": cid_idx + 1,
                        "cluster_size": len(members),
                    }
                )
        return {
            "success": True,
            "method": "butina",
            "butina_cutoff": float(butina_cutoff),
            "max_per_scaffold": cap,
            "num_input": n_total,
            "num_clusters": len(clusters),
            "num_selected": len(selected),
            "selected": selected,
            "clusters": cluster_summary[:50],
            "invalid_smiles": invalid,
        }

    # Default: MaxMinPicker (optionally seeded with known actives so new picks maximize novelty)
    seed_fps: list[Any] = []
    for s in seed_smiles or []:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            seed_fps.append(gen.GetFingerprint(m))

    all_fps = seed_fps + fps
    n_seeds = len(seed_fps)
    picker = MaxMinPicker()

    def _dist_fn(i: int, j: int) -> float:
        return 1.0 - float(DataStructs.TanimotoSimilarity(all_fps[i], all_fps[j]))

    # When a Murcko scaffold cap is requested, pick full ordered ranking and greedily enforce cap
    pick_target = n_total if cap is not None else k
    if n_seeds > 0:
        pick_indices = list(
            picker.LazyPick(_dist_fn, len(all_fps), min(len(all_fps), n_seeds + pick_target), firstPicks=list(range(n_seeds)), seed=int(seed))
        )
        ordered_indices = [idx - n_seeds for idx in pick_indices if idx >= n_seeds]
    else:
        ordered_indices = list(picker.LazyPick(_dist_fn, n_total, pick_target, seed=int(seed)))

    if cap is not None:
        new_indices: list[int] = []
        scaf_counts = defaultdict(int)
        for idx in ordered_indices:
            sc = scaffolds[idx]
            if scaf_counts[sc] >= cap:
                continue
            scaf_counts[sc] += 1
            new_indices.append(idx)
            if len(new_indices) >= k:
                break
    else:
        new_indices = ordered_indices[:k]

    selected = []
    picked_fps = [fps[i] for i in new_indices]
    for rank, orig_idx in enumerate(new_indices):
        others = [picked_fps[j] for j in range(len(picked_fps)) if j != rank]
        nn_sim = max(DataStructs.BulkTanimotoSimilarity(fps[orig_idx], others)) if others else 0.0
        selected.append({**valid[orig_idx], "pick_rank": rank + 1, "nearest_picked_tanimoto": round(float(nn_sim), 4)})

    mean_nn = round(float(np.mean([s["nearest_picked_tanimoto"] for s in selected])), 4) if selected else 0.0
    return {
        "success": True,
        "method": "maxmin",
        "max_per_scaffold": cap,
        "num_input": n_total,
        "num_seeds": n_seeds,
        "num_selected": len(selected),
        "mean_nearest_neighbor_tanimoto": mean_nn,
        "selected": selected,
        "invalid_smiles": invalid,
    }
