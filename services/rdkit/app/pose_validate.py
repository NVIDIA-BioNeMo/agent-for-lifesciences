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

"""Physical and geometric pose validation via PoseBusters + gemmi.

Validates docked poses (batch ligands vs. one receptor PDB) and predicted
protein-ligand complexes (mmCIF or PDB parsed with gemmi, with template or
3D bond-order restoration). Reports compact structured verdicts plus exact
minimum heavy-atom protein-ligand distance and worst steric clash contact so
callers get actionable residue-level diagnostics without discarding structures.
"""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
from typing import Any, Optional

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDetermineBonds

logger = logging.getLogger(__name__)

MAX_LIGANDS = 256
# When a receptor exceeds this many ATOM/HETATM lines, crop PoseBusters'
# receptor Mol to residues within _POCKET_CROP_MARGIN_A of the ligand batch
# bounding box (well beyond PoseBusters' 5 A protein-contact / overlap range).
_POCKET_CROP_ATOM_THRESHOLD = 500
_POCKET_CROP_MARGIN_A = 15.0

# Standard covalent / vdW radii (Angstroms) for clash reporting.
_VDW_RADII: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "B": 1.92,
    "SI": 2.10,
}
_DEFAULT_VDW = 1.70

# Fraction of vdW sum below which a heavy-atom contact is flagged as a clash
# in the direct geometric contact summary (mirrors PoseBusters' 0.75 cutoff).
_CLASH_VDW_FRACTION = 0.75

# Standard polymer / solvent residue names skipped when auto-discovering
# small-molecule ligands from a predicted mmCIF/PDB complex.
_STANDARD_POLYMER_RESNAMES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "SEC", "PYL", "HID", "HIE", "HIP", "CYX", "ASH", "GLH", "LYN",
    "A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI",
    "HOH", "WAT", "DOD", "H2O", "SOL",
})

# Key PoseBusters docking checks we surface explicitly (if present in the
# PoseBusters output DataFrame for the installed version).
_KEY_PB_CHECKS = (
    "mol_pred_loaded",
    "mol_cond_loaded",
    "sanitization",
    "inchi_convertible",
    "all_atoms_connected",
    "bond_lengths",
    "bond_angles",
    "internal_steric_clash",
    "aromatic_ring_flatness",
    "non-aromatic_ring_non-flatness",
    "double_bond_flatness",
    "internal_energy",
    "protein-ligand_maximum_distance",
    "minimum_distance_to_protein",
    "minimum_distance_to_organic_cofactors",
    "minimum_distance_to_inorganic_cofactors",
    "minimum_distance_to_waters",
    "volume_overlap_with_protein",
    "volume_overlap_with_organic_cofactors",
    "volume_overlap_with_inorganic_cofactors",
    "volume_overlap_with_waters",
    "tetrahedral_chirality",
    "double_bond_stereochemistry",
)

_THREAD_LOCAL = threading.local()
_BASE_DOCK_CONFIG: Optional[dict[str, Any]] = None
_BASE_CONFIG_LOCK = threading.Lock()


def _posebusters_num_threads() -> int:
    """Thread count for PoseBusters' internal energy conformer ensemble.

    Defaults to 1 so RDKit does not spawn host-core-count C++ threads inside a
    1-core cgroup-limited container (which causes severe CFS throttling).
    """
    raw = os.environ.get("POSEBUSTERS_NUM_THREADS", "1").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def _build_buster_config(*, include_energy_ratio: bool = True) -> dict[str, Any]:
    """Return a deep-copied PoseBusters ``dock`` config with bounded threads."""
    global _BASE_DOCK_CONFIG
    with _BASE_CONFIG_LOCK:
        if _BASE_DOCK_CONFIG is None:
            from posebusters import PoseBusters

            _BASE_DOCK_CONFIG = copy.deepcopy(PoseBusters(config="dock").config)
        cfg = copy.deepcopy(_BASE_DOCK_CONFIG)

    num_threads = _posebusters_num_threads()
    modules: list[dict[str, Any]] = []
    for mod in cfg.get("modules") or []:
        is_energy = mod.get("function") == "energy_ratio" or (
            str(mod.get("name") or "").strip().lower() == "energy ratio"
        )
        if is_energy:
            if not include_energy_ratio:
                continue
            params = dict(mod.get("parameters") or {})
            params["num_threads"] = num_threads
            mod = {**mod, "parameters": params}
        modules.append(mod)
    cfg["modules"] = modules
    return cfg


def _get_buster(*, include_energy_ratio: bool = True) -> Any:
    """Return a thread-local PoseBusters docking validator for the requested mode."""
    cache: Optional[dict[bool, Any]] = getattr(_THREAD_LOCAL, "busters", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.busters = cache
    key = bool(include_energy_ratio)
    buster = cache.get(key)
    if buster is None:
        from posebusters import PoseBusters

        buster = PoseBusters(config=_build_buster_config(include_energy_ratio=key))
        cache[key] = buster
    return buster


def _crop_receptor_pdb_for_ligands(
    receptor_pdb: str,
    lig_mols: list[Optional[Chem.Mol]],
    *,
    margin_a: float = _POCKET_CROP_MARGIN_A,
    atom_threshold: int = _POCKET_CROP_ATOM_THRESHOLD,
) -> str:
    """Keep whole residues within ``margin_a`` of the ligand batch bounding box.

    PoseBusters checks protein contacts within 5 A and vdW overlap (< 2.5 A), so
    a 15 A residue-level margin preserves exact check outcomes while avoiding
    full-protein overhead on large receptors (e.g. 6,000+ atom enzymes).
    """
    lines = receptor_pdb.splitlines()
    atom_lines = [ln for ln in lines if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54]
    if len(atom_lines) <= atom_threshold:
        return receptor_pdb

    lig_pts: list[list[float]] = []
    for mol in lig_mols:
        if mol is None or mol.GetNumConformers() == 0:
            continue
        conf = mol.GetConformer()
        for idx in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(idx)
            lig_pts.append([float(pos.x), float(pos.y), float(pos.z)])
    if not lig_pts:
        return receptor_pdb

    pts = np.asarray(lig_pts, dtype=float)
    lo = pts.min(axis=0) - margin_a
    hi = pts.max(axis=0) + margin_a

    keep_residues: set[tuple[str, str, str]] = set()
    for ln in atom_lines:
        try:
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue
        if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and lo[2] <= z <= hi[2]:
            keep_residues.add((ln[21:22], ln[22:26], ln[26:27]))

    if not keep_residues:
        # All ligands sit outside the margin; keep full receptor so max-distance
        # and clash reporting remain exact.
        return receptor_pdb

    kept_lines = [
        ln
        for ln in atom_lines
        if (ln[21:22], ln[22:26], ln[26:27]) in keep_residues
    ]
    if not kept_lines or len(kept_lines) >= len(atom_lines):
        return receptor_pdb
    kept_lines.append("END")
    return "\n".join(kept_lines) + "\n"


def _vdw_radius(symbol: str) -> float:
    return _VDW_RADII.get(symbol.strip().upper(), _DEFAULT_VDW)


def _receptor_heavy_atoms(
    receptor_pdb: str,
) -> tuple[np.ndarray, list[float], list[dict[str, Any]]]:
    """Parse heavy-atom coordinates, vdW radii, and residue labels from receptor PDB."""
    coords: list[list[float]] = []
    radii: list[float] = []
    meta: list[dict[str, Any]] = []

    for line in receptor_pdb.splitlines():
        if not line.startswith(("ATOM", "HETATM")) or len(line) < 54:
            continue
        resname = line[17:20].strip().upper()
        if resname in ("HOH", "WAT", "DOD", "H2O"):
            continue
        atom_name = line[12:16].strip()
        elem = (line[76:78].strip() if len(line) >= 78 else "").upper()
        if not elem:
            letters = "".join(ch for ch in atom_name if ch.isalpha())
            elem = letters[:1].upper() if letters else "C"
        if elem in ("H", "D"):
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        chain = line[21:22].strip()
        resnum = line[22:26].strip()
        coords.append([x, y, z])
        radii.append(_vdw_radius(elem))
        meta.append({
            "chain": chain,
            "resname": resname,
            "resnum": resnum,
            "residue": f"{chain}:{resname}{resnum}" if chain else f"{resname}{resnum}",
            "atom": atom_name,
            "element": elem,
        })

    if not coords:
        return np.zeros((0, 3), dtype=float), [], []
    return np.asarray(coords, dtype=float), radii, meta


def _closest_protein_contact(
    lig_mol: Chem.Mol,
    rec_coords: np.ndarray,
    rec_radii: list[float],
    rec_meta: list[dict[str, Any]],
) -> tuple[Optional[float], Optional[dict[str, Any]]]:
    """Compute exact min heavy-atom distance and worst vdW overlap against receptor."""
    if not len(rec_coords) or lig_mol.GetNumConformers() == 0:
        return None, None

    conf = lig_mol.GetConformer()
    lig_coords_list: list[list[float]] = []
    lig_radii: list[float] = []
    lig_info: list[dict[str, Any]] = []

    for atom in lig_mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        sym = atom.GetSymbol().upper()
        lig_coords_list.append([float(pos.x), float(pos.y), float(pos.z)])
        lig_radii.append(_vdw_radius(sym))
        lig_info.append({"idx": atom.GetIdx(), "element": sym})

    if not lig_coords_list:
        return None, None

    lig_coords = np.asarray(lig_coords_list, dtype=float)
    rec_r = np.asarray(rec_radii, dtype=float)
    lig_r = np.asarray(lig_radii, dtype=float)

    # Bounding-box prefilter around ligand (+6 A margin) keeps O(N_rec) tiny.
    lo = lig_coords.min(axis=0) - 6.0
    hi = lig_coords.max(axis=0) + 6.0
    mask = np.all((rec_coords >= lo) & (rec_coords <= hi), axis=1)
    if not np.any(mask):
        # Fallback to global min distance when ligand sits far from receptor.
        dists = np.linalg.norm(
            lig_coords[:, None, :] - rec_coords[None, :, :], axis=2
        )
        min_d = float(dists.min())
        return round(min_d, 3), None

    sub_indices = np.nonzero(mask)[0]
    sub_rec = rec_coords[sub_indices]
    sub_r = rec_r[sub_indices]

    dists = np.linalg.norm(lig_coords[:, None, :] - sub_rec[None, :, :], axis=2)
    min_flat = int(np.argmin(dists))
    min_li, min_ri_local = divmod(min_flat, dists.shape[1])
    min_dist = float(dists[min_li, min_ri_local])

    vdw_sums = lig_r[:, None] + sub_r[None, :]
    ratios = dists / np.maximum(vdw_sums, 1e-6)
    worst_flat = int(np.argmin(ratios))
    w_li, w_ri_local = divmod(worst_flat, ratios.shape[1])
    worst_ratio = float(ratios[w_li, w_ri_local])
    worst_dist = float(dists[w_li, w_ri_local])
    worst_vdw = float(vdw_sums[w_li, w_ri_local])

    worst_clash: Optional[dict[str, Any]] = None
    if worst_ratio < _CLASH_VDW_FRACTION:
        rec_entry = rec_meta[int(sub_indices[w_ri_local])]
        worst_clash = {
            "receptor_residue": rec_entry["residue"],
            "receptor_atom": rec_entry["atom"],
            "receptor_element": rec_entry["element"],
            "ligand_atom_idx": lig_info[w_li]["idx"],
            "ligand_element": lig_info[w_li]["element"],
            "distance_a": round(worst_dist, 3),
            "vdw_sum_a": round(worst_vdw, 3),
            "vdw_ratio": round(worst_ratio, 3),
        }

    return round(min_dist, 3), worst_clash


def _parse_ligand_mol(
    *,
    sdf: Optional[str] = None,
    pdb: Optional[str] = None,
    template_smiles: Optional[str] = None,
) -> tuple[Optional[Chem.Mol], Optional[str]]:
    """Parse one ligand SDF or PDB into a sanitized 3D RDKit Mol."""
    if sdf:
        mol = Chem.MolFromMolBlock(sdf, removeHs=False, sanitize=True)
        if mol is None:
            raw = Chem.MolFromMolBlock(sdf, removeHs=False, sanitize=False)
            if raw is not None and template_smiles:
                tmpl = Chem.MolFromSmiles(template_smiles)
                if tmpl is not None:
                    try:
                        mol = AllChem.AssignBondOrdersFromTemplate(tmpl, raw)
                        Chem.SanitizeMol(mol)
                    except Exception:  # noqa: BLE001
                        mol = None
        if mol is None:
            return None, "Could not parse ligand SDF into a valid RDKit molecule"
        if mol.GetNumConformers() == 0:
            return None, "Ligand SDF has no 3D conformer"
        return mol, None

    if pdb:
        raw = Chem.MolFromPDBBlock(
            pdb, removeHs=False, sanitize=False, proximityBonding=True
        )
        if raw is None:
            return None, "Could not parse ligand PDB block"
        mol = None
        if template_smiles:
            tmpl = Chem.MolFromSmiles(template_smiles)
            if tmpl is not None:
                try:
                    raw_no_h = Chem.RemoveHs(raw, sanitize=False)
                    mol = AllChem.AssignBondOrdersFromTemplate(tmpl, raw_no_h)
                    Chem.SanitizeMol(mol)
                except Exception:  # noqa: BLE001
                    mol = None
        if mol is None:
            has_h = any(a.GetAtomicNum() == 1 for a in raw.GetAtoms())
            if has_h:
                try:
                    cand = Chem.Mol(raw)
                    rdDetermineBonds.DetermineBondOrders(cand, charge=0)
                    Chem.SanitizeMol(cand)
                    mol = cand
                except Exception:  # noqa: BLE001
                    mol = None
        if mol is None:
            try:
                mol = Chem.MolFromPDBBlock(pdb, removeHs=False, sanitize=True)
            except Exception:  # noqa: BLE001
                mol = None
        if mol is None:
            return None, "Could not restore ligand bond orders from PDB block"
        if mol.GetNumConformers() == 0:
            return None, "Ligand PDB has no 3D conformer"
        return mol, None

    return None, "Ligand entry must supply either 'sdf' or 'pdb'"


def _extract_from_complex(
    *,
    complex_mmcif: Optional[str] = None,
    complex_pdb: Optional[str] = None,
    ligand_chains: Optional[list[dict[str, Any]]] = None,
) -> tuple[Optional[str], list[dict[str, Any]], Optional[str]]:
    """Split a predicted mmCIF/PDB complex via gemmi into receptor PDB + ligand PDB entries."""
    import gemmi

    try:
        if complex_mmcif:
            doc = gemmi.cif.read_string(complex_mmcif)
            st = gemmi.make_structure_from_block(doc.sole_block())
        elif complex_pdb:
            st = gemmi.read_pdb_string(complex_pdb)
        else:
            return None, [], "Either complex_mmcif or complex_pdb must be supplied"
    except Exception as exc:  # noqa: BLE001
        return None, [], f"gemmi failed to parse complex structure: {exc}"

    if len(st) == 0:
        return None, [], "Complex structure contains no models"

    model = st[0]
    requested_by_chain: dict[str, dict[str, Any]] = {}
    if ligand_chains:
        for spec in ligand_chains:
            cid = str(spec.get("chain_id") or "").strip()
            if cid:
                requested_by_chain[cid] = dict(spec)

    # Build a receptor-only Structure and collect ligand residues.
    rec_st = gemmi.Structure()
    rec_st.name = st.name or "receptor"
    rec_model = gemmi.Model("1")
    extracted_ligands: list[dict[str, Any]] = []

    for chain in model:
        rec_chain = gemmi.Chain(chain.name)
        for res in chain:
            resname = res.name.strip().upper()
            subchain = res.subchain.strip() if hasattr(res, "subchain") else ""
            is_requested = (
                chain.name in requested_by_chain
                or (subchain and subchain in requested_by_chain)
            )
            heavy_count = sum(1 for atom in res if atom.element.name not in ("H", "D"))

            if requested_by_chain:
                is_ligand = is_requested and resname not in ("HOH", "WAT", "DOD", "H2O")
            else:
                is_ligand = (
                    resname not in _STANDARD_POLYMER_RESNAMES
                    and heavy_count >= 4
                )

            if is_ligand:
                spec = requested_by_chain.get(chain.name) or requested_by_chain.get(subchain) or {}
                lig_st = gemmi.Structure()
                lig_model = gemmi.Model("1")
                lig_chain = gemmi.Chain("Z")
                lig_chain.add_residue(res)
                lig_model.add_chain(lig_chain)
                lig_st.add_model(lig_model)
                lig_pdb = lig_st.make_pdb_string()
                extracted_ligands.append({
                    "name": spec.get("name") or f"{chain.name}:{resname}{res.seqid.num}",
                    "chain_id": chain.name,
                    "resname": resname,
                    "pdb": lig_pdb,
                    "template_smiles": spec.get("template_smiles") or spec.get("smiles"),
                    "ccd": spec.get("ccd"),
                })
            elif resname not in ("HOH", "WAT", "DOD", "H2O"):
                rec_chain.add_residue(res)

        if len(rec_chain) > 0:
            rec_model.add_chain(rec_chain)

    rec_st.add_model(rec_model)
    receptor_pdb = rec_st.make_pdb_string()
    if not extracted_ligands:
        return receptor_pdb, [], None
    return receptor_pdb, extracted_ligands, None


def _run_posebusters_one(
    lig_mol: Chem.Mol,
    receptor_mol: Optional[Chem.Mol],
    *,
    include_energy_ratio: bool = True,
) -> tuple[dict[str, bool], list[str]]:
    """Run PoseBusters docking checks on one ligand against a pre-parsed receptor."""
    buster = _get_buster(include_energy_ratio=include_energy_ratio)
    df = buster.bust([lig_mol], None, receptor_mol, full_report=False)
    if df is None or len(df) == 0:
        return {}, ["posebusters_empty_result"]

    row = df.iloc[0].to_dict()
    checks: dict[str, bool] = {}
    failed: list[str] = []

    for col, val in row.items():
        if isinstance(val, (bool, np.bool_)):
            ok = bool(val)
            checks[str(col)] = ok
            if not ok:
                failed.append(str(col))
        elif val is None or (isinstance(val, float) and np.isnan(val)):
            # PoseBusters writes NaN when a check is inapplicable (e.g., no
            # organic cofactors or no waters in receptor) -- not a failure.
            continue

    # Preserve canonical ordering on failed_checks where available.
    key_order = {name: i for i, name in enumerate(_KEY_PB_CHECKS)}
    failed.sort(key=lambda name: (key_order.get(name, 999), name))
    return checks, failed


def validate_poses(
    *,
    receptor_pdb: Optional[str] = None,
    ligands: Optional[list[dict[str, Any]]] = None,
    complex_mmcif: Optional[str] = None,
    complex_pdb: Optional[str] = None,
    ligand_chains: Optional[list[dict[str, Any]]] = None,
    include_energy_ratio: bool = True,
    timeout_s: Optional[float] = None,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Validate docked poses or predicted complexes with PoseBusters.

    Supports two calling conventions:
    1. Batch docking mode: ``receptor_pdb`` + ``ligands=[{name, sdf | pdb, template_smiles}]``.
    2. Predicted complex mode: ``complex_mmcif`` or ``complex_pdb`` (+ optional
       ``ligand_chains=[{chain_id, template_smiles, ccd}]``), split via ``gemmi``.

    ``include_energy_ratio=False`` runs all 17 geometry/steric/volume-overlap
    checks while skipping the 50-conformer UFF ensemble (used for library-scale
    screening). ``timeout_s`` sets a server-side deadline so a timed-out HTTP
    caller never leaves an uncancellable thread pinning container CPU.
    """
    RDLogger.DisableLog("rdApp.*")
    deadline = (
        time.monotonic() + float(timeout_s)
        if timeout_s is not None and float(timeout_s) > 0
        else None
    )

    if complex_mmcif or complex_pdb:
        extracted_rec, extracted_ligs, err = _extract_from_complex(
            complex_mmcif=complex_mmcif,
            complex_pdb=complex_pdb,
            ligand_chains=ligand_chains,
        )
        if err:
            return None, err
        receptor_pdb = extracted_rec
        ligands = extracted_ligs
        if not ligands:
            return {
                "total": 0,
                "passed": 0,
                "failed": 0,
                "results": [],
                "truncated": False,
            }, None

    if not receptor_pdb or not receptor_pdb.strip():
        return None, "receptor_pdb (or complex_mmcif / complex_pdb) is required"
    if not ligands:
        return None, "No ligands were provided for pose validation"
    if len(ligands) > MAX_LIGANDS:
        return None, f"{len(ligands)} ligands exceeds the {MAX_LIGANDS} per-call limit"

    # Parse ligands first so large receptors can be cropped to the pocket region
    # before building the RDKit receptor Mol for PoseBusters.
    parsed: list[tuple[str, Optional[Chem.Mol], Optional[str]]] = []
    for idx, entry in enumerate(ligands):
        name = str(entry.get("name") or f"ligand_{idx + 1}")
        lig_mol, parse_err = _parse_ligand_mol(
            sdf=entry.get("sdf"),
            pdb=entry.get("pdb"),
            template_smiles=entry.get("template_smiles") or entry.get("smiles"),
        )
        parsed.append((name, lig_mol, parse_err))

    pb_receptor_pdb = _crop_receptor_pdb_for_ligands(
        receptor_pdb, [mol for _, mol, _ in parsed]
    )
    receptor_mol = Chem.MolFromPDBBlock(
        pb_receptor_pdb, sanitize=False, removeHs=False, proximityBonding=False
    )
    if receptor_mol is None:
        return None, "Could not parse receptor PDB for PoseBusters validation"
    rec_coords, rec_radii, rec_meta = _receptor_heavy_atoms(receptor_pdb)

    results: list[dict[str, Any]] = []
    truncated = False
    for name, lig_mol, parse_err in parsed:
        if deadline is not None and time.monotonic() >= deadline:
            truncated = True
            logger.warning(
                "Pose validation hit %.1fs server deadline after %d/%d ligand(s); returning partial results",
                float(timeout_s or 0.0),
                len(results),
                len(parsed),
            )
            break
        if parse_err or lig_mol is None:
            results.append({
                "name": name,
                "passes_all": False,
                "failed_checks": ["mol_pred_loaded"],
                "checks": {"mol_pred_loaded": False},
                "min_protein_ligand_distance_a": None,
                "worst_clash": None,
                "error": parse_err or "Failed to parse ligand",
            })
            continue

        min_dist, worst_clash = _closest_protein_contact(
            lig_mol, rec_coords, rec_radii, rec_meta
        )
        try:
            checks, failed_checks = _run_posebusters_one(
                lig_mol,
                receptor_mol,
                include_energy_ratio=include_energy_ratio,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("PoseBusters failed on %s: %s", name, exc)
            checks = {}
            failed_checks = ["posebusters_error"]
            if worst_clash is not None:
                failed_checks.append("minimum_distance_to_protein")
            results.append({
                "name": name,
                "passes_all": False,
                "failed_checks": failed_checks,
                "checks": checks,
                "min_protein_ligand_distance_a": min_dist,
                "worst_clash": worst_clash,
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue

        # Also flag if direct heavy-atom vdW overlap detected a clash that
        # PoseBusters skipped (e.g. non-standard receptor atom typing).
        if worst_clash is not None and "minimum_distance_to_protein" not in failed_checks:
            checks["minimum_distance_to_protein"] = False
            failed_checks.append("minimum_distance_to_protein")

        passes_all = len(failed_checks) == 0
        results.append({
            "name": name,
            "passes_all": passes_all,
            "failed_checks": failed_checks,
            "checks": checks,
            "min_protein_ligand_distance_a": min_dist,
            "worst_clash": worst_clash,
            "error": None,
        })

    passed = sum(1 for r in results if r["passes_all"])
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
        "truncated": truncated,
    }, None
