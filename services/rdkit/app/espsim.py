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

"""Vectorized analytical 3D Shape + Electrostatic Potential Similarity (ESP-Sim).

Pure CPU (RDKit + NumPy + SciPy). Strictly zero PyTorch imports.

Implements exact Gaussian overlap integrals for both:
  1. Steric / Shape similarity (Grant & Pickup / ROCS atomic vdW Gaussians)
  2. Electrostatic Potential (ESP) similarity via the 3-Gaussian Coulomb kernel
     expansion of Good, Hodgkin & Richards (1992) / Heid et al. (2021, JCIM),
     supporting both Carbo (cosine) and Tanimoto metrics.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdMolDescriptors
from scipy.spatial.distance import cdist

logger = logging.getLogger(__name__)

# Grant & Pickup Gaussian shape parameters (kappa = 2.41798793, p = 2.7)
_SHAPE_KAPPA = 2.41798793
_SHAPE_AMP = 2.7

# Good et al. (1992) / ESP-Sim 3-Gaussian expansion of 1/r (Angstrom^-2 exponents)
# strictly positive-definite L2 kernel: V(r) = sum_i q_i sum_m c_m exp(-a_m ||r - r_i||^2)
_ESP_COEFFS = np.array([0.3001, 0.9716, 0.1268], dtype=np.float64)
_ESP_EXPS = np.array([0.0499, 0.3026, 2.2380], dtype=np.float64)

# Precomputed 3x3 cross-term matrices for vectorized ESP overlap
_ESP_CC = np.outer(_ESP_COEFFS, _ESP_COEFFS)  # (3, 3)
_ESP_SUM = _ESP_EXPS[:, None] + _ESP_EXPS[None, :]  # (3, 3)
_ESP_PROD_OVER_SUM = np.outer(_ESP_EXPS, _ESP_EXPS) / _ESP_SUM  # (3, 3)
_ESP_PREFACTOR = _ESP_CC * np.power(np.pi / _ESP_SUM, 1.5)  # (3, 3)

_PT = Chem.GetPeriodicTable()


def _vdw_radii(mol: Chem.Mol) -> np.ndarray:
    radii = np.empty(mol.GetNumAtoms(), dtype=np.float64)
    for i, atom in enumerate(mol.GetAtoms()):
        r = _PT.GetRvdw(atom.GetAtomicNum())
        radii[i] = float(r) if r > 0.1 else 1.7
    return radii


def _partial_charges(mol: Chem.Mol, charge_method: str = "mmff94") -> tuple[np.ndarray, str]:
    """Compute partial atomic charges using MMFF94 (preferred) or Gasteiger fallback."""
    n = mol.GetNumAtoms()
    method = (charge_method or "mmff94").lower()
    if method == "mmff94":
        props = AllChem.MMFFGetMoleculeProperties(mol)
        if props is not None:
            charges = np.array([float(props.GetMMFFPartialCharge(i)) for i in range(n)], dtype=np.float64)
            if np.all(np.isfinite(charges)) and np.any(np.abs(charges) > 1e-6):
                return charges, "mmff94"

    AllChem.ComputeGasteigerCharges(mol)
    charges = np.zeros(n, dtype=np.float64)
    for i, atom in enumerate(mol.GetAtoms()):
        try:
            q = float(atom.GetProp("_GasteigerCharge"))
            charges[i] = q if np.isfinite(q) else 0.0
        except Exception:
            charges[i] = 0.0
    return charges, "gasteiger"


def _gaussian_shape_overlap(
    coords_a: np.ndarray,
    alphas_a: np.ndarray,
    coords_b: np.ndarray,
    alphas_b: np.ndarray,
) -> float:
    """Analytical atomic Gaussian steric volume overlap (vectorized)."""
    d2 = cdist(coords_a, coords_b, metric="sqeuclidean")  # (Na, Nb)
    a_sum = alphas_a[:, None] + alphas_b[None, :]
    a_red = (alphas_a[:, None] * alphas_b[None, :]) / a_sum
    pref = (_SHAPE_AMP ** 2) * np.power(np.pi / a_sum, 1.5)
    return float(np.sum(pref * np.exp(-a_red * d2)))


def _gaussian_esp_overlap(
    coords_a: np.ndarray,
    charges_a: np.ndarray,
    coords_b: np.ndarray,
    charges_b: np.ndarray,
) -> float:
    """Analytical 3-Gaussian electrostatic potential L2 inner product (vectorized)."""
    d2 = cdist(coords_a, coords_b, metric="sqeuclidean")  # (Na, Nb)
    qq = np.outer(charges_a, charges_b)  # (Na, Nb)
    # Sum over the 9 Gaussian cross-terms without allocating giant 4D tensors
    total = 0.0
    for m in range(3):
        for n in range(3):
            total += float(_ESP_PREFACTOR[m, n]) * float(
                np.sum(qq * np.exp(-float(_ESP_PROD_OVER_SUM[m, n]) * d2))
            )
    return total


def _similarity_from_overlaps(o_ab: float, o_aa: float, o_bb: float, metric: str = "carbo") -> float:
    if o_aa <= 1e-12 or o_bb <= 1e-12:
        return 0.0
    if metric == "tanimoto":
        denom = o_aa + o_bb - o_ab
        return float(o_ab / denom) if abs(denom) > 1e-12 else 0.0
    # Default: Carbo index (cosine similarity in [-1, 1])
    return float(np.clip(o_ab / np.sqrt(o_aa * o_bb), -1.0, 1.0))


def _ensure_3d(mol: Chem.Mol, num_confs: int = 10, seed: int = 42) -> Chem.Mol:
    """Ensure molecule has explicit hydrogens and 3D conformer(s)."""
    has_3d = mol.GetNumConformers() > 0 and mol.GetConformer().Is3D()
    if has_3d:
        # Preserve existing 3D coordinates while adding hydrogens with coordinates
        return Chem.AddHs(mol, addCoords=True)
    m = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useSmallRingTorsions = True
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=max(1, int(num_confs)), params=params))
    if not cids:
        AllChem.EmbedMolecule(m, randomSeed=int(seed))
        cids = [0] if m.GetNumConformers() > 0 else []
    if not cids:
        raise ValueError("Failed to generate 3D conformer for molecule.")
    for cid in cids:
        try:
            AllChem.MMFFOptimizeMolecule(m, confId=cid, maxIters=200)
        except Exception:
            try:
                AllChem.UFFOptimizeMolecule(m, confId=cid, maxIters=200)
            except Exception:
                pass
    return m


def _mol_from_input(sdf_or_smiles: str, is_sdf: bool = False) -> Chem.Mol:
    raw = sdf_or_smiles or ""
    if not raw.strip():
        raise ValueError("Empty molecule input.")
    if is_sdf or "\n" in raw or "V2000" in raw or "V3000" in raw:
        # Preserve leading blank title line of MDL molblocks (never call .strip() on SDF!)
        block = raw.rstrip("\r\n") + "\n"
        mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=True)
        if mol is None:
            mol = Chem.MolFromMolBlock(block, removeHs=True, sanitize=True)
    else:
        mol = Chem.MolFromSmiles(raw.strip())
    if mol is None:
        raise ValueError("Could not parse molecule from SDF/SMILES.")
    return mol


def _align_conformer(probe: Chem.Mol, ref: Chem.Mol, probe_cid: int, ref_cid: int, align_mode: str) -> None:
    mode = (align_mode or "crippen").lower()
    if mode == "none":
        return
    if probe.GetNumAtoms() < 3 or ref.GetNumAtoms() < 3:
        return
    if mode == "mmff":
        p_props = AllChem.MMFFGetMoleculeProperties(probe)
        r_props = AllChem.MMFFGetMoleculeProperties(ref)
        if p_props is not None and r_props is not None:
            o3a = rdMolAlign.GetO3A(probe, ref, p_props, r_props, prbCid=probe_cid, refCid=ref_cid)
            o3a.Align()
            return
    # Default (and fallback): Crippen LogP/MR O3A — works across diverse scaffolds & heterocycles
    p_contrib = rdMolDescriptors._CalcCrippenContribs(probe)
    r_contrib = rdMolDescriptors._CalcCrippenContribs(ref)
    o3a = rdMolAlign.GetCrippenO3A(probe, ref, p_contrib, r_contrib, prbCid=probe_cid, refCid=ref_cid)
    o3a.Align()


def compute_espsim(
    reference: str,
    candidates: list[dict[str, Any]],
    charge_method: str = "mmff94",
    metric: str = "carbo",
    align: str = "crippen",
    shape_weight: float = 0.5,
    esp_weight: float = 0.5,
    num_confs: int = 10,
    include_aligned_sdf: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Score one or more candidate molecules against a 3D reference by Shape + ESP similarity."""
    import io

    metric_low = (metric or "carbo").lower()
    align_low = (align or "crippen").lower()
    if metric_low not in ("carbo", "tanimoto"):
        raise ValueError(f"Unsupported metric '{metric}'. Use 'carbo' or 'tanimoto'.")
    if align_low not in ("crippen", "mmff", "none"):
        raise ValueError(f"Unsupported align mode '{align}'. Use 'crippen', 'mmff', or 'none'.")

    ref_raw = _mol_from_input(reference)
    ref_mol = _ensure_3d(ref_raw, num_confs=1, seed=seed)
    ref_cid = 0
    ref_coords = ref_mol.GetConformer(ref_cid).GetPositions()
    ref_alphas = _SHAPE_KAPPA / (_vdw_radii(ref_mol) ** 2)
    ref_charges, ref_charge_used = _partial_charges(ref_mol, charge_method)
    ref_esp_self = _gaussian_esp_overlap(ref_coords, ref_charges, ref_coords, ref_charges)

    # Pre-cache Gasteiger reference charges so if any probe falls back from MMFF94 to Gasteiger,
    # both sides are compared on the same charge scale (prevents cross-scale Tanimoto distortion).
    ref_gast_charges: Optional[np.ndarray] = None
    ref_gast_esp_self: Optional[float] = None
    if ref_charge_used == "mmff94":
        ref_gast_charges, _ = _partial_charges(ref_mol, "gasteiger")
        ref_gast_esp_self = _gaussian_esp_overlap(ref_coords, ref_gast_charges, ref_coords, ref_gast_charges)

    ref_shape_self = _gaussian_shape_overlap(ref_coords, ref_alphas, ref_coords, ref_alphas)

    w_sum = max(1e-9, float(shape_weight) + float(esp_weight))
    sw = float(shape_weight) / w_sum
    ew = float(esp_weight) / w_sum

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        cid_label = str(cand.get("id") or f"cand_{idx + 1}")
        mol_text = cand.get("sdf") or cand.get("smiles") or ""
        is_sdf = bool(cand.get("sdf"))
        try:
            probe_raw = _mol_from_input(mol_text, is_sdf=is_sdf)
            probe_mol = _ensure_3d(probe_raw, num_confs=1 if is_sdf else num_confs, seed=seed + idx)
            probe_alphas = _SHAPE_KAPPA / (_vdw_radii(probe_mol) ** 2)
            probe_charges, probe_charge_used = _partial_charges(probe_mol, charge_method)

            # Ensure matched charge model on reference & probe
            if probe_charge_used == "gasteiger" and ref_charge_used == "mmff94" and ref_gast_charges is not None:
                eff_ref_q = ref_gast_charges
                eff_ref_esp_self = ref_gast_esp_self or ref_esp_self
            else:
                eff_ref_q = ref_charges
                eff_ref_esp_self = ref_esp_self

            best_entry: Optional[dict[str, Any]] = None
            best_raw_combined = -1e9
            best_cid = 0
            for conf in probe_mol.GetConformers():
                conf_id = conf.GetId()
                _align_conformer(probe_mol, ref_mol, conf_id, ref_cid, align_low)
                p_coords = probe_mol.GetConformer(conf_id).GetPositions()

                p_shape_self = _gaussian_shape_overlap(p_coords, probe_alphas, p_coords, probe_alphas)
                o_shape = _gaussian_shape_overlap(ref_coords, ref_alphas, p_coords, probe_alphas)
                shape_sim = _similarity_from_overlaps(o_shape, ref_shape_self, p_shape_self, metric="tanimoto")

                p_esp_self = _gaussian_esp_overlap(p_coords, probe_charges, p_coords, probe_charges)
                o_esp = _gaussian_esp_overlap(ref_coords, eff_ref_q, p_coords, probe_charges)
                esp_sim = _similarity_from_overlaps(o_esp, eff_ref_esp_self, p_esp_self, metric=metric_low)

                combined = sw * shape_sim + ew * esp_sim
                if best_entry is None or combined > best_raw_combined:
                    best_raw_combined = combined
                    best_cid = conf_id
                    best_entry = {
                        "id": cid_label,
                        "smiles": Chem.MolToSmiles(Chem.RemoveHs(probe_mol)),
                        "shape_sim": round(shape_sim, 4),
                        "esp_sim": round(esp_sim, 4),
                        "combined_sim": round(combined, 4),
                        "charge_method": probe_charge_used,
                        "best_conformer": int(conf_id),
                    }

            assert best_entry is not None
            if include_aligned_sdf:
                probe_mol.SetProp("_Name", cid_label)
                probe_mol.SetProp("espsim_shape", str(best_entry["shape_sim"]))
                probe_mol.SetProp("espsim_esp", str(best_entry["esp_sim"]))
                probe_mol.SetProp("espsim_combined", str(best_entry["combined_sim"]))
                sio = io.StringIO()
                writer = Chem.SDWriter(sio)
                writer.write(probe_mol, confId=best_cid)
                writer.close()
                best_entry["aligned_sdf"] = sio.getvalue()
            results.append(best_entry)
        except Exception as exc:
            errors.append({"id": cid_label, "error": str(exc)})

    results.sort(key=lambda r: r["combined_sim"], reverse=True)
    return {
        "success": True,
        "reference_smiles": Chem.MolToSmiles(Chem.RemoveHs(ref_mol)),
        "reference_charge_method": ref_charge_used,
        "metric": metric_low,
        "align": align_low,
        "weights": {"shape": round(sw, 3), "esp": round(ew, 3)},
        "results": results,
        "errors": errors,
    }
