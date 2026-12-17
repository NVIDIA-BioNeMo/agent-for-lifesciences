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

"""DEL (DNA-Encoded Library) curation, synthon enrichment, and PU-bagged ML.

Provides two core scientific pipelines for DNA-encoded library triage:

1. ``curate_del``: detects and cleaves common DNA-attachment linker stubs
   (PEG-amide, propargyl-amide, triazole-PEG, terminal azide/alkyne, dummy
   attachment atoms, or user-supplied SMARTS), caps attachment points with a
   methyl group (mimicking off-DNA amide/alkyl synthesis), canonicalizes and
   deduplicates cleaved structures, and aggregates read counts per unique
   off-DNA molecule.

2. ``analyze_del``: performs BRICS retrosynthetic decomposition into
   monosynthons and disynthon pairs with Fisher's exact test + Benjamini-
   Hochberg FDR q-values, and trains a Positive-Unlabeled (PU) bagged ensemble
   (RandomForest or HistGradientBoosting) over Morgan + physicochemical
   features with Murcko scaffold-split cross-validation, bootstrap epistemic
   uncertainty, and optional counter-target selectivity modeling.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Optional

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

logger = logging.getLogger(__name__)

MAX_CURATE_RECORDS = 10_000
MAX_ANALYZE_RECORDS = 10_000
MAX_CANDIDATES = 5_000
MIN_CORE_HEAVY_ATOMS = 4

# Organic / medicinal-chemistry element whitelist (H, B, C, N, O, F, Si, P, S, Cl, Br, I).
# Lanthanide/metal DNA-tag surrogates such as [Dy] or coordination metals fail
# downstream RDKit/Vina/ADMET pipelines and are rejected when ``reject_non_organic=True``.
ALLOWED_ORGANIC_ATOMIC_NUMS: frozenset[int] = frozenset(
    {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}
)

# Ordered most-specific first so long PEG/EDA/propargyl-amide tags cleave cleanly
# before shorter terminal stubs.
DEFAULT_LINKER_SMARTS: tuple[tuple[str, str], ...] = (
    ("peg3_amide_linker", "C(=O)NCCOCCOCCO"),
    ("peg2_amide_linker", "C(=O)NCCOCCO"),
    ("methylamide_peg2_ether_linker", "[CH3][NX3H1][CX3](=O)CCOCCO"),
    ("methylamide_peg2_linker", "[CH3][NX3H1][CX3](=O)CCOCC"),
    ("methylamide_peg1_linker", "[CH3][NX3H1][CX3](=O)COCC"),
    ("methylamide_eda_amide_linker", "[CH3][NX3H1][CX3](=O)CCNC(=O)"),
    ("eda_amide_linker", "C(=O)NCCNC(=O)C"),
    ("propargyl_amide_linker", "C(=O)NCC#C"),
    ("triazole_peg_linker", "c1cn(CCOCCO)nn1"),
    ("triazole_ethyl_linker", "c1cn(CCO)nn1"),
    ("azido_alkyl_amide_linker", "C(=O)NCCN=[N+]=[N-]"),
    ("alkynyl_amine_linker", "NCC#C"),
    ("alkynyl_ether_linker", "OCC#C"),
)

# Terminal N-methylamide DNA-headpiece cap (`CNC(=O)-core`), common in WuXi/HitGen
# off-DNA DEL exports. Applied only when ``cleave_methylamide_cap=True`` so callers
# with genuine N-methylamide drug cores can disable it cleanly.
METHYLAMIDE_CAP_LINKER: tuple[str, str] = (
    "methylamide_cap_linker",
    "[CH3][NX3H1][CX3](=O)",
)

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _largest_organic_fragment(mol: Chem.Mol) -> Chem.Mol:
    """Keep the largest connected fragment (desalting)."""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) <= 1:
        return mol
    best = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms()))
    try:
        Chem.SanitizeMol(best)
        return best
    except Exception:  # noqa: BLE001
        return mol


def _replace_dummy_atoms(mol: Chem.Mol, cap_with_methyl: bool) -> tuple[Chem.Mol, bool]:
    """Replace any dummy attachment atom (`*` / atomic num 0) with CH3 or H."""
    has_dummy = any(a.GetAtomicNum() == 0 for a in mol.GetAtoms())
    if not has_dummy:
        return mol, False
    rw = Chem.RWMol(mol)
    for atom in list(rw.GetAtoms()):
        if atom.GetAtomicNum() == 0:
            atom.SetIsotope(0)
            atom.SetFormalCharge(0)
            atom.SetNumRadicalElectrons(0)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
            if cap_with_methyl:
                atom.SetAtomicNum(6)
            else:
                atom.SetAtomicNum(1)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
        if not cap_with_methyl:
            out = Chem.RemoveHs(out)
        return out, True
    except Exception:  # noqa: BLE001
        return mol, False


def _cleave_single_smarts(
    mol: Chem.Mol,
    pattern: Chem.Mol,
    cap_with_methyl: bool,
) -> tuple[Chem.Mol, bool]:
    """Cleave a terminal linker matching ``pattern`` and cap the attachment bond."""
    matches = mol.GetSubstructMatches(pattern)
    if not matches:
        return mol, False

    total_heavy = mol.GetNumHeavyAtoms()
    # Prefer the match whose removal leaves the largest intact core >= MIN_CORE_HEAVY_ATOMS.
    for match_atoms in matches:
        match_set = set(match_atoms)
        if total_heavy - len(match_set) < MIN_CORE_HEAVY_ATOMS:
            continue

        # Identify single bond(s) connecting the linker match to the rest of the molecule.
        cut_bonds: list[tuple[int, int, int]] = []  # (bond_idx, core_atom, linker_atom)
        for idx in match_set:
            atom = mol.GetAtomWithIdx(idx)
            for bond in atom.GetBonds():
                other = bond.GetOtherAtomIdx(idx)
                if other not in match_set:
                    cut_bonds.append((bond.GetIdx(), other, idx))

        # Only cleave terminal linkers (attached by a single exocyclic bond).
        if len(cut_bonds) != 1:
            continue

        bond_idx, core_atom_idx, linker_atom_idx = cut_bonds[0]
        bond = mol.GetBondWithIdx(bond_idx)
        if bond.IsInRing() or bond.GetBondType() != Chem.rdchem.BondType.SINGLE:
            continue

        # Determine which atoms belong to the linker side (reachable from
        # linker_atom_idx without crossing bond_idx).
        visited: set[int] = {linker_atom_idx}
        stack = [linker_atom_idx]
        while stack:
            cur = stack.pop()
            for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
                nb_idx = nb.GetIdx()
                if nb_idx == core_atom_idx or nb_idx in visited:
                    continue
                visited.add(nb_idx)
                stack.append(nb_idx)

        if total_heavy - len(visited) < MIN_CORE_HEAVY_ATOMS:
            continue

        # Rebuild molecule keeping only core atoms, optionally methyl-capping
        # the core attachment atom (or keeping the carbonyl C as methyl if the
        # cleaved bond was C(=O)-core vs core-C(=O)N...).
        rw = Chem.RWMol(mol)
        if cap_with_methyl:
            cap_idx = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(core_atom_idx, cap_idx, Chem.rdchem.BondType.SINGLE)
        for remove_idx in sorted(visited, reverse=True):
            rw.RemoveAtom(remove_idx)
        candidate = rw.GetMol()
        try:
            Chem.SanitizeMol(candidate)
            candidate = _largest_organic_fragment(candidate)
            if candidate.GetNumHeavyAtoms() >= MIN_CORE_HEAVY_ATOMS:
                return candidate, True
        except Exception:  # noqa: BLE001
            continue

    return mol, False


def _compile_linkers(
    linker_smarts: Optional[list[str]],
    *,
    cleave_methylamide_cap: bool = True,
) -> tuple[list[tuple[str, Chem.Mol]], Optional[str]]:
    compiled: list[tuple[str, Chem.Mol]] = []
    if linker_smarts:
        for idx, sm in enumerate(linker_smarts):
            text = str(sm or "").strip()
            if not text:
                return [], f"linker_smarts[{idx}] is empty"
            q = Chem.MolFromSmarts(text)
            if q is None:
                return [], f"Invalid linker SMARTS '{text}': could not be parsed"
            compiled.append((f"custom_linker_{idx + 1}", q))
    default_entries = list(DEFAULT_LINKER_SMARTS)
    if cleave_methylamide_cap:
        default_entries.append(METHYLAMIDE_CAP_LINKER)
    for name, sm in default_entries:
        q = Chem.MolFromSmarts(sm)
        if q is not None:
            compiled.append((name, q))
    return compiled, None


def _disallowed_elements(mol: Chem.Mol) -> list[str]:
    """Return sorted element symbols for atoms outside ALLOWED_ORGANIC_ATOMIC_NUMS."""
    bad = {
        a.GetSymbol()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() not in ALLOWED_ORGANIC_ATOMIC_NUMS
    }
    return sorted(bad)


def curate_del(
    records: list[dict[str, Any]],
    *,
    linker_smarts: Optional[list[str]] = None,
    cap_with_methyl: bool = True,
    dedup: bool = True,
    cleave_methylamide_cap: bool = True,
    reject_non_organic: bool = True,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Cleave DNA linkers, cap attachment points, canonicalize, and aggregate counts."""
    RDLogger.DisableLog("rdApp.*")
    if not records:
        return None, "No DEL records provided"
    if len(records) > MAX_CURATE_RECORDS:
        return None, f"{len(records)} records exceeds the {MAX_CURATE_RECORDS} per-call limit"

    compiled_linkers, err = _compile_linkers(
        linker_smarts,
        cleave_methylamide_cap=cleave_methylamide_cap,
    )
    if err:
        return None, err

    # Identify numeric count fields present across records.
    count_keys: set[str] = set()
    for rec in records:
        for k, v in rec.items():
            if k in ("id", "name", "smiles", "original_smiles"):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if k == "count" or k.endswith("_count") or k.startswith("count_"):
                    count_keys.add(k)
    sorted_count_keys = sorted(count_keys)

    curated_rows: list[dict[str, Any]] = []
    by_canonical: dict[str, dict[str, Any]] = {}
    invalid: list[dict[str, Any]] = []
    linkers_cleaved = 0

    for idx, rec in enumerate(records):
        rec_id = str(rec.get("id") or rec.get("name") or f"del_{idx + 1}")
        raw_smiles = str(rec.get("smiles") or "").strip()
        if not raw_smiles:
            invalid.append({"id": rec_id, "smiles": raw_smiles, "error": "empty SMILES"})
            continue

        mol = Chem.MolFromSmiles(raw_smiles)
        if mol is None:
            invalid.append({"id": rec_id, "smiles": raw_smiles, "error": "unparseable SMILES"})
            continue

        mol = _largest_organic_fragment(mol)
        cleaved = False
        matched_linker: Optional[str] = None

        mol, dummy_replaced = _replace_dummy_atoms(mol, cap_with_methyl)
        if dummy_replaced:
            cleaved = True
            matched_linker = "dummy_attachment"

        if reject_non_organic:
            bad_elems = _disallowed_elements(mol)
            if bad_elems:
                invalid.append(
                    {
                        "id": rec_id,
                        "smiles": raw_smiles,
                        "error": f"contains non-organic/metal atom(s): {', '.join(bad_elems)}",
                    }
                )
                continue

        for lname, pattern in compiled_linkers:
            mol, did_cleave = _cleave_single_smarts(mol, pattern, cap_with_methyl)
            if did_cleave:
                cleaved = True
                matched_linker = lname
                break

        if cleaved:
            linkers_cleaved += 1

        canon = Chem.MolToSmiles(mol, isomericSmiles=True)
        counts = {
            k: float(rec[k])
            for k in sorted_count_keys
            if isinstance(rec.get(k), (int, float)) and not isinstance(rec.get(k), bool)
        }

        if dedup and canon in by_canonical:
            agg = by_canonical[canon]
            agg["merged_ids"].append(rec_id)
            agg["merged_count"] += 1
            for k, val in counts.items():
                agg["counts"][k] = agg["counts"].get(k, 0.0) + val
            if cleaved and not agg["linker_cleaved"]:
                agg["linker_cleaved"] = True
                agg["matched_linker"] = matched_linker
        else:
            row: dict[str, Any] = {
                "id": rec_id,
                "smiles": canon,
                "original_smiles": raw_smiles,
                "linker_cleaved": cleaved,
                "matched_linker": matched_linker,
                "merged_count": 1,
                "merged_ids": [rec_id],
                "counts": dict(counts),
            }
            curated_rows.append(row)
            if dedup:
                by_canonical[canon] = row

    # Flatten counts onto each row for direct CSV/table ergonomics.
    output_rows: list[dict[str, Any]] = []
    for row in curated_rows:
        flat: dict[str, Any] = {
            "id": row["id"],
            "smiles": row["smiles"],
            "linker_cleaved": row["linker_cleaved"],
            "matched_linker": row["matched_linker"],
            "merged_count": row["merged_count"],
        }
        for k in sorted_count_keys:
            val = row["counts"].get(k, 0.0)
            flat[k] = int(val) if float(val).is_integer() else round(val, 4)
        output_rows.append(flat)

    valid_total = len(records) - len(invalid)
    return {
        "input_count": len(records),
        "valid_count": valid_total,
        "unique_count": len(output_rows),
        "duplicates_merged": max(0, valid_total - len(output_rows)),
        "linkers_cleaved": linkers_cleaved,
        "count_columns": sorted_count_keys,
        "curated": output_rows,
        "invalid": invalid[:50],
    }, None


# ---------------------------------------------------------------------------
# DEL Synthon Enrichment & PU-Bagged ML
# ---------------------------------------------------------------------------


def _brics_synthons(mol: Chem.Mol) -> list[str]:
    """Decompose ``mol`` into canonicalized BRICS synthon SMILES (dummy-stripped)."""
    try:
        frags = BRICS.BRICSDecompose(mol, minFragmentSize=3)
    except Exception:  # noqa: BLE001
        return []
    cleaned: set[str] = set()
    for frag in frags:
        # Replace numbered BRICS dummy tags like `[3*]` with plain `[*]` so
        # identical building blocks attached via different reaction vectors
        # aggregate into the same chemical synthon.
        fmol = Chem.MolFromSmiles(frag)
        if fmol is None:
            continue
        for atom in fmol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                atom.SetIsotope(0)
        try:
            cleaned.add(Chem.MolToSmiles(fmol, isomericSmiles=False))
        except Exception:  # noqa: BLE001
            continue
    return sorted(cleaned)


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        rank = rank_rev + 1
        q = min(running_min, p_values[idx] * m / rank)
        running_min = q
        q_sorted[rank_rev] = min(1.0, max(0.0, q))
    out = [0.0] * m
    for pos, orig_idx in enumerate(order):
        out[orig_idx] = q_sorted[pos]
    return out


def _synthon_table(
    synthon_to_indices: dict[str, list[int]],
    pos_mask: np.ndarray,
    target_counts: np.ndarray,
    selectivity_ratios: Optional[np.ndarray],
    *,
    min_support: int = 2,
    top_k: int = 40,
) -> list[dict[str, Any]]:
    """Compute enrichment ratio, Fisher exact p-value, and BH-FDR q-value."""
    from scipy.stats import fisher_exact

    n_total = len(pos_mask)
    n_pos = int(pos_mask.sum())
    n_neg = n_total - n_pos
    if n_total == 0 or n_pos == 0 or n_neg == 0:
        return []

    pos_rate = n_pos / n_total
    raw_rows: list[dict[str, Any]] = []
    p_values: list[float] = []

    for synthon, indices in synthon_to_indices.items():
        if len(indices) < min_support:
            continue
        idx_arr = np.asarray(indices, dtype=int)
        pos_with = int(pos_mask[idx_arr].sum())
        if pos_with == 0:
            continue
        neg_with = len(indices) - pos_with
        pos_without = n_pos - pos_with
        neg_without = n_neg - neg_with

        _odds, p_val = fisher_exact(
            [[pos_with, pos_without], [neg_with, neg_without]],
            alternative="greater",
        )
        obs_rate = pos_with / len(indices)
        enrichment = obs_rate / max(pos_rate, 1e-9)
        row: dict[str, Any] = {
            "synthon": synthon,
            "n_total": len(indices),
            "n_enriched": pos_with,
            "hit_rate": round(obs_rate, 4),
            "enrichment_ratio": round(enrichment, 3),
            "p_value": float(p_val),
            "mean_target_count": round(float(target_counts[idx_arr].mean()), 2),
        }
        if selectivity_ratios is not None:
            row["mean_selectivity_ratio"] = round(
                float(selectivity_ratios[idx_arr].mean()), 3
            )
        raw_rows.append(row)
        p_values.append(float(p_val))

    if not raw_rows:
        return []

    q_values = _benjamini_hochberg(p_values)
    for row, q in zip(raw_rows, q_values):
        row["q_value"] = round(q, 6)
        row["p_value"] = round(row["p_value"], 6)

    raw_rows.sort(key=lambda r: (r["q_value"], -r["enrichment_ratio"], -r["n_enriched"]))
    return raw_rows[:top_k]


def _featurize_mols(mols: list[Chem.Mol]) -> np.ndarray:
    """2048-bit Morgan r=2 fingerprint + 6 physicochemical descriptors."""
    n = len(mols)
    X = np.zeros((n, 2048 + 6), dtype=np.float32)
    for i, mol in enumerate(mols):
        X[i, :2048] = _MORGAN_GEN.GetFingerprintAsNumPy(mol)
        X[i, 2048] = Descriptors.MolWt(mol) / 500.0
        X[i, 2049] = Crippen.MolLogP(mol) / 5.0
        X[i, 2050] = rdMolDescriptors.CalcTPSA(mol) / 140.0
        X[i, 2051] = rdMolDescriptors.CalcNumHBD(mol) / 5.0
        X[i, 2052] = rdMolDescriptors.CalcNumHBA(mol) / 10.0
        X[i, 2053] = rdMolDescriptors.CalcNumRotatableBonds(mol) / 10.0
    return X


def _scaffold_smiles(mol: Chem.Mol) -> str:
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        return scaf or Chem.MolToSmiles(mol, isomericSmiles=False)
    except Exception:  # noqa: BLE001
        return Chem.MolToSmiles(mol, isomericSmiles=False)


def _scaffold_folds(scaffolds: list[str], y: np.ndarray, n_splits: int) -> list[np.ndarray]:
    """Assign Murcko scaffold groups to balanced folds preserving positive rate."""
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, scaf in enumerate(scaffolds):
        groups[scaf].append(idx)

    # Sort largest scaffold clusters first and place into the fold with fewest
    # samples (breaking ties by fewest positives) so every fold gets positives.
    ordered = sorted(groups.values(), key=len, reverse=True)
    k = max(2, min(int(n_splits), len(ordered)))
    folds: list[list[int]] = [[] for _ in range(k)]
    fold_pos = [0] * k

    for members in ordered:
        n_p = int(y[members].sum())
        if n_p > 0:
            target_fold = min(range(k), key=lambda f: (fold_pos[f], len(folds[f])))
        else:
            target_fold = min(range(k), key=lambda f: len(folds[f]))
        folds[target_fold].extend(members)
        fold_pos[target_fold] += n_p

    return [np.asarray(f, dtype=int) for f in folds if f]


def _make_estimator(model_type: str, seed: int) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

    if model_type == "hist_gb":
        return HistGradientBoostingClassifier(
            max_depth=6,
            max_iter=100,
            learning_rate=0.08,
            random_state=seed,
        )
    return RandomForestClassifier(
        n_estimators=60,
        max_depth=12,
        min_samples_leaf=2,
        n_jobs=1,
        random_state=seed,
    )


def _fit_pu_bagging(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    *,
    n_bags: int,
    model_type: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Train a PU-bagged ensemble (Mordelet & Vert 2014) and return (mean, std)."""
    pos_idx = np.nonzero(y_train == 1)[0]
    unl_idx = np.nonzero(y_train == 0)[0]
    if len(pos_idx) < 2 or len(unl_idx) < 2:
        p = float(y_train.mean()) if len(y_train) else 0.5
        return (
            np.full(len(X_eval), p, dtype=float),
            np.zeros(len(X_eval), dtype=float),
        )

    rng = np.random.default_rng(seed)
    sample_u_size = min(len(unl_idx), max(len(pos_idx), min(3 * len(pos_idx), len(unl_idx))))
    preds = np.zeros((n_bags, len(X_eval)), dtype=float)

    for b in range(n_bags):
        # Bootstrap positives + random unlabeled subsample (treated as pseudo-negatives).
        p_sample = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        u_sample = rng.choice(unl_idx, size=sample_u_size, replace=False)
        idx = np.concatenate([p_sample, u_sample])
        yb = np.concatenate([
            np.ones(len(p_sample), dtype=int),
            np.zeros(len(u_sample), dtype=int),
        ])
        est = _make_estimator(model_type, seed + b * 31 + 7)
        est.fit(X_train[idx], yb)
        proba = est.predict_proba(X_eval)
        pos_col = list(est.classes_).index(1) if 1 in est.classes_ else -1
        preds[b] = proba[:, pos_col] if pos_col >= 0 else 0.0

    return preds.mean(axis=0), preds.std(axis=0)


def _enrichment_factor(y_true: np.ndarray, scores: np.ndarray, fraction: float) -> float:
    n = len(y_true)
    n_pos = int(y_true.sum())
    if n == 0 or n_pos == 0:
        return 0.0
    k = max(1, int(math.ceil(n * fraction)))
    top_idx = np.argsort(-scores)[:k]
    hits = int(y_true[top_idx].sum())
    expected = n_pos * (k / n)
    return round(hits / max(expected, 1e-9), 3)


def _run_pu_cv_and_score(
    X: np.ndarray,
    y: np.ndarray,
    scaffolds: list[str],
    X_cand: Optional[np.ndarray],
    *,
    n_bags: int,
    cv_folds: int,
    model_type: str,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Scaffold-split CV + full-dataset PU-bagged predictions and uncertainties."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    n = len(y)
    n_pos = int(y.sum())
    n_unl = n - n_pos
    if n_pos < 4 or n_unl < 4:
        base = np.full(n, n_pos / max(n, 1), dtype=float)
        zeros = np.zeros(n, dtype=float)
        cand_mean = (
            np.full(len(X_cand), n_pos / max(n, 1), dtype=float)
            if X_cand is not None
            else None
        )
        cand_std = np.zeros(len(X_cand), dtype=float) if X_cand is not None else None
        return (
            {
                "evaluated": False,
                "reason": (
                    f"Too few positives ({n_pos}) or unlabeled ({n_unl}) compounds "
                    "for scaffold-split CV (need at least 4 of each)."
                ),
            },
            base,
            zeros,
            cand_mean,
            cand_std,
        )

    folds = _scaffold_folds(scaffolds, y, cv_folds)
    oof_mean = np.zeros(n, dtype=float)
    oof_std = np.zeros(n, dtype=float)
    oof_seen = np.zeros(n, dtype=bool)
    fold_aucs: list[float] = []

    for f_idx, val_idx in enumerate(folds):
        train_mask = np.ones(n, dtype=bool)
        train_mask[val_idx] = False
        train_idx = np.nonzero(train_mask)[0]
        if int(y[train_idx].sum()) < 2 or int((y[train_idx] == 0).sum()) < 2:
            continue
        m_val, s_val = _fit_pu_bagging(
            X[train_idx],
            y[train_idx],
            X[val_idx],
            n_bags=max(5, min(n_bags, 15)),
            model_type=model_type,
            seed=seed + f_idx * 1009,
        )
        oof_mean[val_idx] = m_val
        oof_std[val_idx] = s_val
        oof_seen[val_idx] = True
        if len(np.unique(y[val_idx])) == 2:
            fold_aucs.append(float(roc_auc_score(y[val_idx], m_val)))

    cv_metrics: dict[str, Any] = {
        "evaluated": bool(oof_seen.any()),
        "split": "murcko_scaffold",
        "folds": len(folds),
        "n_bags": n_bags,
        "model_type": model_type,
    }
    if oof_seen.any() and len(np.unique(y[oof_seen])) == 2:
        y_eval = y[oof_seen]
        s_eval = oof_mean[oof_seen]
        cv_metrics["roc_auc"] = round(float(roc_auc_score(y_eval, s_eval)), 4)
        cv_metrics["pr_auc"] = round(float(average_precision_score(y_eval, s_eval)), 4)
        cv_metrics["ef_5pct"] = _enrichment_factor(y_eval, s_eval, 0.05)
        cv_metrics["ef_10pct"] = _enrichment_factor(y_eval, s_eval, 0.10)
        if fold_aucs:
            cv_metrics["fold_roc_auc_mean"] = round(float(np.mean(fold_aucs)), 4)
            cv_metrics["fold_roc_auc_std"] = round(float(np.std(fold_aucs)), 4)

    # Fit final ensemble for candidate scoring (and use out-of-fold scores for
    # library compounds so library rankings are never optimistically overfit!).
    cand_mean = cand_std = None
    if X_cand is not None and len(X_cand):
        cand_mean, cand_std = _fit_pu_bagging(
            X, y, X_cand, n_bags=n_bags, model_type=model_type, seed=seed + 99991
        )
    if not oof_seen.all():
        full_mean, full_std = _fit_pu_bagging(
            X, y, X, n_bags=n_bags, model_type=model_type, seed=seed + 55555
        )
        oof_mean[~oof_seen] = full_mean[~oof_seen]
        oof_std[~oof_seen] = full_std[~oof_seen]

    return cv_metrics, oof_mean, oof_std, cand_mean, cand_std


def analyze_del(
    records: list[dict[str, Any]],
    *,
    candidates: Optional[list[dict[str, Any]]] = None,
    enrichment_threshold: Optional[float] = None,
    min_target_count: float = 1.0,
    selectivity_threshold: float = 2.0,
    n_bags: int = 15,
    cv_folds: int = 5,
    model_type: str = "random_forest",
    seed: int = 42,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Run BRICS synthon enrichment + PU-bagged ML with scaffold-split CV."""
    RDLogger.DisableLog("rdApp.*")
    if not records:
        return None, "No DEL records provided"
    if len(records) > MAX_ANALYZE_RECORDS:
        return None, f"{len(records)} records exceeds the {MAX_ANALYZE_RECORDS} per-call limit"
    if candidates and len(candidates) > MAX_CANDIDATES:
        return None, f"{len(candidates)} candidates exceeds the {MAX_CANDIDATES} per-call limit"
    if model_type not in ("random_forest", "hist_gb"):
        return None, f"Unknown model_type '{model_type}'; expected 'random_forest' or 'hist_gb'"

    n_bags = max(3, min(int(n_bags), 50))
    cv_folds = max(2, min(int(cv_folds), 10))

    parsed: list[dict[str, Any]] = []
    mols: list[Chem.Mol] = []
    invalid_records: list[dict[str, Any]] = []
    has_counter = False
    has_matrix = False
    has_explicit_label = False

    for idx, rec in enumerate(records):
        rec_id = str(rec.get("id") or rec.get("name") or f"del_{idx + 1}")
        smi = str(rec.get("smiles") or "").strip()
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            invalid_records.append({"id": rec_id, "smiles": smi, "error": "unparseable SMILES"})
            continue

        t_cnt = rec.get("target_count")
        if t_cnt is None:
            t_cnt = rec.get("count", 0.0)
        try:
            target_count = float(t_cnt)
        except (TypeError, ValueError):
            target_count = 0.0

        c_cnt = rec.get("counter_count")
        counter_count: Optional[float] = None
        if c_cnt is not None and c_cnt != "":
            try:
                counter_count = float(c_cnt)
                has_counter = True
            except (TypeError, ValueError):
                counter_count = None

        m_cnt = rec.get("matrix_count")
        matrix_count: Optional[float] = None
        if m_cnt is not None and m_cnt != "":
            try:
                matrix_count = float(m_cnt)
                has_matrix = True
            except (TypeError, ValueError):
                matrix_count = None

        explicit = rec.get("enriched")
        if isinstance(explicit, bool):
            has_explicit_label = True

        parsed.append({
            "id": rec_id,
            "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
            "target_count": target_count,
            "counter_count": counter_count,
            "matrix_count": matrix_count,
            "enriched": explicit if isinstance(explicit, bool) else None,
        })
        mols.append(mol)

    if len(parsed) < 6:
        return None, (
            f"Only {len(parsed)} valid molecule(s) could be parsed; "
            "DEL analysis needs at least 6 valid compounds."
        )

    target_counts = np.asarray([r["target_count"] for r in parsed], dtype=float)
    if has_matrix:
        matrix_counts = np.asarray(
            [r["matrix_count"] if r["matrix_count"] is not None else 0.0 for r in parsed],
            dtype=float,
        )
        enrichment_vals = (target_counts + 1.0) / (matrix_counts + 1.0)
    else:
        med = float(np.median(target_counts))
        enrichment_vals = (target_counts + 1.0) / (max(med, 0.0) + 1.0)

    selectivity_ratios: Optional[np.ndarray] = None
    if has_counter:
        counter_counts = np.asarray(
            [r["counter_count"] if r["counter_count"] is not None else 0.0 for r in parsed],
            dtype=float,
        )
        selectivity_ratios = (target_counts + 1.0) / (counter_counts + 1.0)

    # Determine Positive (P) vs Unlabeled (U) labels.
    if has_explicit_label:
        pos_mask = np.asarray([bool(r["enriched"]) for r in parsed], dtype=bool)
    else:
        if enrichment_threshold is not None:
            thresh = float(enrichment_threshold)
        else:
            # Default: upper quartile of enrichment (min 2.0x median/matrix)
            q75 = float(np.quantile(enrichment_vals, 0.75))
            thresh = max(2.0, q75)
        pos_mask = (target_counts >= float(min_target_count)) & (enrichment_vals >= thresh)
        # Fallback if a sparse count distribution left < 10% positives: take top 20% with target_count >= min_target_count.
        if int(pos_mask.sum()) < max(4, int(0.05 * len(parsed))):
            eligible = target_counts >= float(min_target_count)
            if int(eligible.sum()) >= 4:
                cutoff = float(np.quantile(enrichment_vals[eligible], 0.80))
                pos_mask = eligible & (enrichment_vals >= cutoff)

    # 1. BRICS monosynthon & disynthon enrichment
    mono_index: dict[str, list[int]] = defaultdict(list)
    di_index: dict[str, list[int]] = defaultdict(list)
    scaffolds: list[str] = []

    for i, mol in enumerate(mols):
        scaffolds.append(_scaffold_smiles(mol))
        synthons = _brics_synthons(mol)
        for s in synthons:
            mono_index[s].append(i)
        for a, b in combinations(synthons, 2):
            di_index[f"{a} + {b}"].append(i)

    monosynthons = _synthon_table(
        mono_index, pos_mask, target_counts, selectivity_ratios, min_support=2, top_k=40
    )
    disynthons = _synthon_table(
        di_index, pos_mask, target_counts, selectivity_ratios, min_support=2, top_k=40
    )

    # 2. Featurize library + optional candidates
    X_lib = _featurize_mols(mols)
    y_target = pos_mask.astype(int)

    cand_parsed: list[dict[str, Any]] = []
    cand_mols: list[Chem.Mol] = []
    invalid_candidates: list[dict[str, Any]] = []
    if candidates:
        for idx, c in enumerate(candidates):
            cid = str(c.get("id") or c.get("name") or f"cand_{idx + 1}")
            smi = str(c.get("smiles") or "").strip()
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is None:
                invalid_candidates.append({"id": cid, "smiles": smi, "error": "unparseable SMILES"})
                continue
            cand_parsed.append({"id": cid, "smiles": Chem.MolToSmiles(mol, isomericSmiles=True)})
            cand_mols.append(mol)

    X_cand = _featurize_mols(cand_mols) if cand_mols else None

    cv_metrics, lib_pu, lib_unc, cand_pu, cand_unc = _run_pu_cv_and_score(
        X_lib,
        y_target,
        scaffolds,
        X_cand,
        n_bags=n_bags,
        cv_folds=cv_folds,
        model_type=model_type,
        seed=seed,
    )

    # Optional counter-target selectivity PU ensemble
    selectivity_cv: Optional[dict[str, Any]] = None
    lib_sel: Optional[np.ndarray] = None
    lib_sel_unc: Optional[np.ndarray] = None
    cand_sel: Optional[np.ndarray] = None
    cand_sel_unc: Optional[np.ndarray] = None
    if selectivity_ratios is not None:
        y_sel = (pos_mask & (selectivity_ratios >= float(selectivity_threshold))).astype(int)
        if int(y_sel.sum()) >= 4 and int((y_sel == 0).sum()) >= 4:
            selectivity_cv, lib_sel, lib_sel_unc, cand_sel, cand_sel_unc = _run_pu_cv_and_score(
                X_lib,
                y_sel,
                scaffolds,
                X_cand,
                n_bags=n_bags,
                cv_folds=cv_folds,
                model_type=model_type,
                seed=seed + 777,
            )

    scored_records: list[dict[str, Any]] = []
    for i, rec in enumerate(parsed):
        row: dict[str, Any] = {
            "id": rec["id"],
            "smiles": rec["smiles"],
            "target_count": rec["target_count"],
            "enrichment": round(float(enrichment_vals[i]), 3),
            "enriched": bool(pos_mask[i]),
            "pu_score": round(float(lib_pu[i]), 4),
            "pu_uncertainty": round(float(lib_unc[i]), 4),
            "scaffold": scaffolds[i],
        }
        if selectivity_ratios is not None:
            row["counter_count"] = rec["counter_count"]
            row["selectivity_ratio"] = round(float(selectivity_ratios[i]), 3)
        if lib_sel is not None and lib_sel_unc is not None:
            row["selectivity_score"] = round(float(lib_sel[i]), 4)
            row["selectivity_uncertainty"] = round(float(lib_sel_unc[i]), 4)
        scored_records.append(row)

    scored_records.sort(
        key=lambda r: (
            -float(r.get("selectivity_score", r["pu_score"])),
            -float(r["pu_score"]),
            r["id"],
        )
    )

    scored_candidates: list[dict[str, Any]] = []
    if cand_parsed and cand_pu is not None and cand_unc is not None:
        for i, c in enumerate(cand_parsed):
            row = {
                "id": c["id"],
                "smiles": c["smiles"],
                "pu_score": round(float(cand_pu[i]), 4),
                "pu_uncertainty": round(float(cand_unc[i]), 4),
            }
            if cand_sel is not None and cand_sel_unc is not None:
                row["selectivity_score"] = round(float(cand_sel[i]), 4)
                row["selectivity_uncertainty"] = round(float(cand_sel_unc[i]), 4)
            scored_candidates.append(row)
        scored_candidates.sort(
            key=lambda r: (
                -float(r.get("selectivity_score", r["pu_score"])),
                -float(r["pu_score"]),
                r["id"],
            )
        )

    return {
        "summary": {
            "total_records": len(parsed),
            "invalid_records": len(invalid_records),
            "n_enriched": int(pos_mask.sum()),
            "n_unlabeled": int((~pos_mask).sum()),
            "unique_scaffolds": len(set(scaffolds)),
            "unique_monosynthons": len(mono_index),
            "unique_disynthons": len(di_index),
            "has_counter_target": has_counter,
            "has_matrix_control": has_matrix,
            "candidates_scored": len(scored_candidates),
        },
        "cv_metrics": cv_metrics,
        "selectivity_cv_metrics": selectivity_cv,
        "monosynthons": monosynthons,
        "disynthons": disynthons,
        "scored_records": scored_records,
        "scored_candidates": scored_candidates,
        "invalid_records": invalid_records[:50],
        "invalid_candidates": invalid_candidates[:50],
    }, None
