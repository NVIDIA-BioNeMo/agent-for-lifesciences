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

"""Crystallographic electron-density map generation & real-space validation using gemmi.

Pure CPU (gemmi + NumPy). Zero PyTorch imports.
Computes 2mFo-DFc and mFo-DFc maps from MTZ structure factors or pre-computed CCP4 maps,
evaluates ligand and pocket per-atom / per-residue RSCC, RSR, B-factor ratios, altloc &
occupancy diagnostics, unmodeled difference-density peaks, and covalent close-contact flags,
and emits compact cropped CCP4 maps for Mol* volumetric rendering.
"""

from __future__ import annotations

import base64
import logging
import os
import tempfile
from typing import Any, Optional

import gemmi
import numpy as np

logger = logging.getLogger(__name__)

STANDARD_RESIDUES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN",
    "DA", "DT", "DG", "DC", "A", "U", "G", "C",
})
SOLVENT_AND_BUFFER = frozenset({
    "HOH", "WAT", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "DMS", "ACT",
    "CL", "NA", "K", "MG", "CA", "ZN", "MN", "FE", "NI", "CU", "CO", "BR", "IOD",
    "FMT", "MPD", "TRS", "MES", "HEP", "CIT", "ACE", "NME",
})
COVALENT_NUCLEOPHILES = {
    "CYS": {"SG"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "LYS": {"NZ"},
    "TYR": {"OH"},
    "HIS": {"ND1", "NE2"},
}

TWO_FOFC_PAIRS = [
    ("2FOFCWT", "PH2FOFCWT"),
    ("FWT", "PHWT"),
    ("2FOFCWT_no_fill", "PH2FOFCWT_no_fill"),
    ("F_2mFo-DFc", "PHI_2mFo-DFc"),
    ("FP", "PHIC"),
]
FOFC_PAIRS = [
    ("FOFCWT", "PHFOFCWT"),
    ("DELFWT", "PHDELFWT"),
    ("F_mFo-DFc", "PHI_mFo-DFc"),
]


def _read_structure(structure_text: str, fmt: Optional[str] = None) -> gemmi.Structure:
    text = (structure_text or "").strip()
    if not text:
        raise ValueError("Empty structure text.")
    is_cif = (fmt or "").lower() in ("mmcif", "cif", "annotated_cif") or text.lstrip().startswith("data_")
    if is_cif:
        doc = gemmi.cif.read_string(text)
        st = gemmi.make_structure_from_block(doc.sole_block())
    else:
        st = gemmi.read_pdb_string(text)
    if len(st) == 0:
        raise ValueError("Structure contains no coordinate models.")
    return st


def _find_mtz_pair(mtz: gemmi.Mtz, candidates: list[tuple[str, str]], f_col: Optional[str], phi_col: Optional[str]) -> Optional[tuple[str, str]]:
    labels = set(mtz.column_labels())
    if f_col and phi_col:
        if f_col in labels and phi_col in labels:
            return (f_col, phi_col)
        raise ValueError(f"Requested MTZ columns ({f_col}, {phi_col}) not found. Available: {sorted(labels)}")
    for fc, pc in candidates:
        if fc in labels and pc in labels:
            return (fc, pc)
    return None


def _normalize_grid(grid: gemmi.FloatGrid) -> tuple[float, float]:
    arr = np.asarray(grid, dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return 0.0, 0.0
    vals = arr[finite]
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    if std > 1e-8:
        arr[...] = np.where(finite, (arr - mean) / std, 0.0)
    else:
        arr[...] = np.where(finite, arr - mean, 0.0)
    return mean, std


def _read_ccp4_bytes(ccp4_bytes: bytes) -> gemmi.FloatGrid:
    with tempfile.NamedTemporaryFile(suffix=".ccp4", delete=False) as tmp:
        tmp.write(ccp4_bytes)
        path = tmp.name
    try:
        m = gemmi.read_ccp4_map(path, setup=False)
        # Pad any sub-box extent outside the cropped region with 0.0 instead of NaN
        m.setup(0.0)
        return m.grid
    finally:
        if os.path.exists(path):
            os.unlink(path)


def _crop_and_encode_ccp4(grid: gemmi.FloatGrid, center: np.ndarray, half_box_a: float) -> bytes:
    """Write a compact CCP4 sub-map around `center` (+/- half_box_a) for Mol* streaming."""
    c_min = gemmi.Position(float(center[0] - half_box_a), float(center[1] - half_box_a), float(center[2] - half_box_a))
    c_max = gemmi.Position(float(center[0] + half_box_a), float(center[1] + half_box_a), float(center[2] + half_box_a))
    box = gemmi.PositionBox()
    box.extend(c_min)
    box.extend(c_max)

    ccp4 = gemmi.Ccp4Map()
    ccp4.grid = grid.clone()
    ccp4.update_ccp4_header()
    try:
        ccp4.set_extent(grid.unit_cell.fractionalize_box(box))
    except Exception:
        # Non-periodic or already-cropped grid: keep full map.
        pass
    with tempfile.NamedTemporaryFile(suffix=".ccp4", delete=False) as tmp:
        path = tmp.name
    try:
        ccp4.write_ccp4_map(path)
        with open(path, "rb") as fh:
            return fh.read()
    finally:
        if os.path.exists(path):
            os.unlink(path)


def _select_ligand(
    model: gemmi.Model,
    ligand_resname: Optional[str] = None,
    ligand_chain: Optional[str] = None,
    ligand_resnum: Optional[int] = None,
) -> Optional[tuple[str, gemmi.Residue]]:
    explicit = bool(ligand_resname or ligand_resnum is not None)
    best: Optional[tuple[int, str, gemmi.Residue]] = None
    for chain in model:
        if ligand_chain and chain.name != ligand_chain:
            continue
        for res in chain:
            name = res.name.strip().upper()
            if explicit:
                if ligand_resname and name != ligand_resname.strip().upper():
                    continue
                if ligand_resnum is not None and res.seqid.num != ligand_resnum:
                    continue
                if not ligand_resname and (name in STANDARD_RESIDUES or name in SOLVENT_AND_BUFFER):
                    continue
                return (chain.name, res)
            if name in STANDARD_RESIDUES or name in SOLVENT_AND_BUFFER:
                continue
            heavy = sum(1 for a in res if not a.is_hydrogen())
            if heavy >= 4:
                if best is None or heavy > best[0]:
                    best = (heavy, chain.name, res)
    if explicit:
        raise ValueError(
            f"Requested ligand (resname={ligand_resname!r}, chain={ligand_chain!r}, resnum={ligand_resnum!r}) not found in structure."
        )
    if best is not None:
        return (best[1], best[2])
    return None


def _evaluate_region_rscc(
    obs_grid: gemmi.FloatGrid,
    calc_grid: gemmi.FloatGrid,
    atoms: list[gemmi.Atom],
    radius_a: float = 1.8,
) -> tuple[Optional[float], Optional[float]]:
    """Compute real-space correlation coefficient (RSCC) and RSR on grid points within `radius_a` of `atoms`."""
    if not atoms:
        return None, None
    # Sample on a regular local 0.5 A mesh around each atom (works identically for full periodic & sub-box maps).
    step = 0.5
    offsets = np.arange(-radius_a, radius_a + 1e-6, step)
    gx, gy, gz = np.meshgrid(offsets, offsets, offsets, indexing="ij")
    sphere = np.stack([gx, gy, gz], axis=-1)
    sphere = sphere[np.sum(sphere ** 2, axis=-1) <= radius_a ** 2]

    seen: set[tuple[int, int, int]] = set()
    obs_vals: list[float] = []
    calc_vals: list[float] = []
    for atom in atoms:
        if atom.is_hydrogen():
            continue
        base = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)
        pts = base + sphere
        for p in pts:
            key = (int(round(p[0] * 2.0)), int(round(p[1] * 2.0)), int(round(p[2] * 2.0)))
            if key in seen:
                continue
            seen.add(key)
            pos = gemmi.Position(float(p[0]), float(p[1]), float(p[2]))
            ov = float(obs_grid.interpolate_value(pos))
            cv = float(calc_grid.interpolate_value(pos))
            if np.isfinite(ov) and np.isfinite(cv):
                obs_vals.append(ov)
                calc_vals.append(cv)

    if len(obs_vals) < 6:
        return None, None
    o = np.asarray(obs_vals, dtype=np.float64)
    c = np.asarray(calc_vals, dtype=np.float64)
    o_std = float(np.std(o))
    c_std = float(np.std(c))
    if o_std < 1e-8 or c_std < 1e-8:
        rscc = 0.0
    else:
        rscc = float(np.corrcoef(o, c)[0, 1])

    # Scale c onto o's positive amplitude for RSR
    o_shift = np.maximum(o - np.min(o), 0.0)
    c_shift = np.maximum(c - np.min(c), 0.0)
    denom_c = float(np.sum(c_shift))
    if denom_c > 1e-8:
        c_scaled = c_shift * (float(np.sum(o_shift)) / denom_c)
    else:
        c_scaled = c_shift
    denom = float(np.sum(np.abs(o_shift + c_scaled)))
    rsr = float(np.sum(np.abs(o_shift - c_scaled)) / denom) if denom > 1e-8 else 1.0
    return round(rscc, 4), round(rsr, 4)


def _compute_calc_grid(structure: gemmi.Structure, template_grid: gemmi.FloatGrid, resolution_a: float) -> gemmi.FloatGrid:
    """Compute calculated electron density on the same cell/grid as `template_grid`."""
    dencalc = gemmi.DensityCalculatorE()
    dencalc.d_min = max(1.0, float(resolution_a))
    dencalc.rate = 1.5
    dencalc.grid.copy_metadata_from(template_grid)
    dencalc.grid.set_size(template_grid.nu, template_grid.nv, template_grid.nw)
    dencalc.put_model_density_on_grid(structure[0])
    return dencalc.grid


def _find_difference_peaks(
    fofc_grid: gemmi.FloatGrid,
    center: np.ndarray,
    radius_a: float,
    sigma_threshold: float = 3.5,
    max_peaks: int = 10,
) -> list[dict[str, Any]]:
    """Find clustered positive and negative difference-density peaks around the pocket."""
    step = 0.6
    coords = np.arange(-radius_a, radius_a + 1e-6, step)
    candidates: list[tuple[float, float, float, float]] = []
    for dx in coords:
        for dy in coords:
            for dz in coords:
                if dx * dx + dy * dy + dz * dz > radius_a * radius_a:
                    continue
                x, y, z = float(center[0] + dx), float(center[1] + dy), float(center[2] + dz)
                val = float(fofc_grid.interpolate_value(gemmi.Position(x, y, z)))
                if abs(val) >= sigma_threshold:
                    candidates.append((abs(val), val, x, y, z))  # type: ignore[arg-type]
    candidates.sort(key=lambda t: t[0], reverse=True)
    peaks: list[dict[str, Any]] = []
    for _, val, x, y, z in candidates:
        pos = np.array([x, y, z])
        if any(np.linalg.norm(pos - np.array([p["x"], p["y"], p["z"]])) < 2.2 for p in peaks):
            continue
        peaks.append(
            {
                "kind": "positive_unmodeled" if val > 0 else "negative_overmodeled",
                "sigma": round(val, 2),
                "x": round(x, 3),
                "y": round(y, 3),
                "z": round(z, 3),
            }
        )
        if len(peaks) >= max_peaks:
            break
    return peaks


def validate_electron_density(
    structure_text: str,
    structure_format: Optional[str] = None,
    mtz_base64: Optional[str] = None,
    map_2fofc_base64: Optional[str] = None,
    map_fofc_base64: Optional[str] = None,
    f_2fofc_col: Optional[str] = None,
    phi_2fofc_col: Optional[str] = None,
    f_fofc_col: Optional[str] = None,
    phi_fofc_col: Optional[str] = None,
    ligand_resname: Optional[str] = None,
    ligand_chain: Optional[str] = None,
    ligand_resnum: Optional[int] = None,
    pocket_radius_a: float = 5.0,
    crop_pad_a: float = 6.0,
    resolution_a: Optional[float] = None,
) -> dict[str, Any]:
    """Validate crystallographic ligand & pocket density against 2mFo-DFc and mFo-DFc maps."""
    st = _read_structure(structure_text, structure_format)
    model = st[0]

    grid_2fofc: Optional[gemmi.FloatGrid] = None
    grid_fofc: Optional[gemmi.FloatGrid] = None
    mtz_columns_used: dict[str, list[str]] = {}
    eff_resolution = float(resolution_a) if resolution_a else (float(st.resolution) if st.resolution and st.resolution > 0 else 2.0)

    if mtz_base64:
        mtz_bytes = base64.b64decode(mtz_base64)
        with tempfile.NamedTemporaryFile(suffix=".mtz", delete=False) as tmp:
            tmp.write(mtz_bytes)
            mtz_path = tmp.name
        try:
            mtz = gemmi.read_mtz_file(mtz_path)
            if not resolution_a and mtz.resolution_high() > 0:
                eff_resolution = float(mtz.resolution_high())
            pair_2 = _find_mtz_pair(mtz, TWO_FOFC_PAIRS, f_2fofc_col, phi_2fofc_col)
            if pair_2 is None:
                raise ValueError(f"Could not find 2mFo-DFc amplitude/phase columns in MTZ. Available: {mtz.column_labels()}")
            grid_2fofc = mtz.transform_f_phi_to_map(pair_2[0], pair_2[1], sample_rate=3.0)
            _normalize_grid(grid_2fofc)
            mtz_columns_used["2fofc"] = list(pair_2)

            pair_diff = _find_mtz_pair(mtz, FOFC_PAIRS, f_fofc_col, phi_fofc_col)
            if pair_diff is not None:
                grid_fofc = mtz.transform_f_phi_to_map(pair_diff[0], pair_diff[1], sample_rate=3.0)
                _normalize_grid(grid_fofc)
                mtz_columns_used["fofc"] = list(pair_diff)
        finally:
            if os.path.exists(mtz_path):
                os.unlink(mtz_path)
    elif map_2fofc_base64:
        grid_2fofc = _read_ccp4_bytes(base64.b64decode(map_2fofc_base64))
        _normalize_grid(grid_2fofc)
        if map_fofc_base64:
            grid_fofc = _read_ccp4_bytes(base64.b64decode(map_fofc_base64))
            _normalize_grid(grid_fofc)
    else:
        raise ValueError("Provide either mtz_base64 or map_2fofc_base64.")

    assert grid_2fofc is not None
    # Make sure structure cell matches map unit cell for accurate density calculation
    if not st.cell.is_crystal():
        st.cell = grid_2fofc.unit_cell
    if not st.spacegroup_hm:
        st.spacegroup_hm = grid_2fofc.spacegroup.hm if grid_2fofc.spacegroup else "P 1"
    calc_grid = _compute_calc_grid(st, grid_2fofc, eff_resolution)

    selected = _select_ligand(model, ligand_resname, ligand_chain, ligand_resnum)
    if selected is None:
        # Fallback: evaluate the first protein residue cluster if apo crystal
        all_atoms = [a for ch in model for r in ch for a in r if not a.is_hydrogen()]
        if not all_atoms:
            raise ValueError("Structure contains no heavy atoms.")
        coords = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in all_atoms], dtype=np.float64)
        center = coords.mean(axis=0)
        lig_chain_name, lig_res = None, None
        lig_atoms: list[gemmi.Atom] = []
    else:
        lig_chain_name, lig_res = selected
        lig_atoms = [a for a in lig_res if not a.is_hydrogen()]
        coords = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in lig_atoms], dtype=np.float64)
        center = coords.mean(axis=0)

    # Identify pocket residues within pocket_radius_a of ligand heavy atoms (or center if apo)
    pocket_residues: list[tuple[str, gemmi.Residue]] = []
    pocket_b_values: list[float] = []
    altloc_warnings: list[str] = []
    occupancy_warnings: list[str] = []
    covalent_warnings: list[str] = []

    lig_coords = coords if lig_atoms else center[None, :]
    for chain in model:
        for res in chain:
            if lig_res is not None and chain.name == lig_chain_name and res.seqid == lig_res.seqid and res.name == lig_res.name:
                continue
            rname = res.name.strip().upper()
            if rname not in STANDARD_RESIDUES:
                continue
            r_heavy = [a for a in res if not a.is_hydrogen()]
            if not r_heavy:
                continue
            r_xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r_heavy], dtype=np.float64)
            dists = np.linalg.norm(r_xyz[:, None, :] - lig_coords[None, :, :], axis=-1)
            min_d = float(np.min(dists))
            if min_d <= pocket_radius_a:
                pocket_residues.append((chain.name, res))
                pocket_b_values.extend(float(a.b_iso) for a in r_heavy)
                altlocs = sorted({a.altloc for a in r_heavy if a.altloc not in ("", "\x00", " ")})
                if altlocs:
                    altloc_warnings.append(f"{chain.name}:{res.name}{res.seqid.num} has alternate conformations ({','.join(altlocs)})")
                # Sum occupancies across altlocs of the same atom name before flagging partial occupancy
                occ_by_atom: dict[str, float] = {}
                for a in r_heavy:
                    an = a.name.strip()
                    occ_by_atom[an] = occ_by_atom.get(an, 0.0) + float(a.occ)
                low_occ = [v for v in occ_by_atom.values() if v < 0.99]
                if low_occ:
                    min_occ = min(low_occ)
                    occupancy_warnings.append(f"{chain.name}:{res.name}{res.seqid.num} partial occupancy (min summed occ={min_occ:.2f})")
                # Covalent proximity check
                if lig_atoms and rname in COVALENT_NUCLEOPHILES:
                    nuc_names = COVALENT_NUCLEOPHILES[rname]
                    for a in r_heavy:
                        if a.name.strip() in nuc_names:
                            a_pos = np.array([a.pos.x, a.pos.y, a.pos.z])
                            d_lig = float(np.min(np.linalg.norm(lig_coords - a_pos, axis=-1)))
                            if d_lig < 2.1:
                                covalent_warnings.append(
                                    f"Covalent-range contact ({d_lig:.2f} A) between ligand and {chain.name}:{res.name}{res.seqid.num}.{a.name.strip()}"
                                )

    # Ligand diagnostics
    lig_rscc, lig_rsr = _evaluate_region_rscc(grid_2fofc, calc_grid, lig_atoms, radius_a=1.8) if lig_atoms else (None, None)
    ligand_atoms_report: list[dict[str, Any]] = []
    low_density_atoms: list[str] = []
    if lig_atoms:
        lig_altlocs = sorted({a.altloc for a in lig_atoms if a.altloc not in ("", "\x00", " ")})
        if lig_altlocs:
            altloc_warnings.append(f"Ligand {lig_chain_name}:{lig_res.name}{lig_res.seqid.num} has altlocs ({','.join(lig_altlocs)})")
        lig_occ_by_atom: dict[str, float] = {}
        for a in lig_atoms:
            an = a.name.strip()
            lig_occ_by_atom[an] = lig_occ_by_atom.get(an, 0.0) + float(a.occ)
        if any(v < 0.99 for v in lig_occ_by_atom.values()):
            min_occ = min(lig_occ_by_atom.values())
            occupancy_warnings.append(f"Ligand {lig_chain_name}:{lig_res.name}{lig_res.seqid.num} partial occupancy (min summed occ={min_occ:.2f})")
        for a in lig_atoms:
            a_rscc, _ = _evaluate_region_rscc(grid_2fofc, calc_grid, [a], radius_a=1.5)
            sigma_2 = float(grid_2fofc.interpolate_value(a.pos))
            sigma_d = float(grid_fofc.interpolate_value(a.pos)) if grid_fofc is not None else None
            if (a_rscc is not None and a_rscc < 0.70) or sigma_2 < 0.8:
                low_density_atoms.append(a.name.strip())
            ligand_atoms_report.append(
                {
                    "name": a.name.strip(),
                    "element": a.element.name,
                    "rscc": a_rscc,
                    "sigma_2fofc": round(sigma_2, 2),
                    "sigma_fofc": round(sigma_d, 2) if sigma_d is not None else None,
                    "b_factor": round(float(a.b_iso), 2),
                    "occupancy": round(float(a.occ), 2),
                    "altloc": a.altloc.strip() if a.altloc not in ("\x00", "") else "",
                }
            )

    # Pocket residue RSCC table
    pocket_report: list[dict[str, Any]] = []
    for ch_name, res in pocket_residues:
        r_heavy = [a for a in res if not a.is_hydrogen()]
        r_rscc, r_rsr = _evaluate_region_rscc(grid_2fofc, calc_grid, r_heavy, radius_a=1.6)
        pocket_report.append(
            {
                "residue": f"{ch_name}:{res.name}{res.seqid.num}",
                "chain": ch_name,
                "resname": res.name,
                "resnum": res.seqid.num,
                "rscc": r_rscc,
                "rsr": r_rsr,
                "mean_b_factor": round(float(np.mean([a.b_iso for a in r_heavy])), 2),
                "min_occupancy": round(min(float(a.occ) for a in r_heavy), 2),
                "has_altloc": any(a.altloc not in ("", "\x00", " ") for a in r_heavy),
            }
        )
    pocket_report.sort(key=lambda r: (r["rscc"] if r["rscc"] is not None else 1.0))

    lig_mean_b = round(float(np.mean([a.b_iso for a in lig_atoms])), 2) if lig_atoms else None
    pocket_mean_b = round(float(np.mean(pocket_b_values)), 2) if pocket_b_values else None
    b_ratio = round(lig_mean_b / pocket_mean_b, 2) if (lig_mean_b is not None and pocket_mean_b and pocket_mean_b > 0.1) else None

    diff_peaks = (
        _find_difference_peaks(grid_fofc, center, radius_a=pocket_radius_a + 1.5, sigma_threshold=3.5)
        if grid_fofc is not None
        else []
    )

    warnings: list[str] = []
    if lig_rscc is not None and lig_rscc < 0.80:
        warnings.append(f"Low ligand RSCC ({lig_rscc:.2f} < 0.80): ligand pose or identity may be poorly supported by density.")
    if low_density_atoms:
        warnings.append(f"{len(low_density_atoms)} ligand atom(s) have weak density (<0.8 sigma or RSCC<0.70): {', '.join(low_density_atoms[:10])}")
    if b_ratio is not None and b_ratio > 1.5:
        warnings.append(f"Elevated ligand B-factor ratio ({b_ratio:.2f}x pocket mean: {lig_mean_b} vs {pocket_mean_b} A^2) suggests disorder or partial occupancy.")
    warnings.extend(altloc_warnings[:6])
    warnings.extend(occupancy_warnings[:6])
    warnings.extend(covalent_warnings[:4])
    if diff_peaks:
        pos_n = sum(1 for p in diff_peaks if p["kind"] == "positive_unmodeled")
        neg_n = len(diff_peaks) - pos_n
        if pos_n:
            warnings.append(f"{pos_n} positive mFo-DFc peak(s) (>= +3.5 sigma) in pocket: possible unmodeled water, ion, alt-conformer, or ligand extension.")
        if neg_n:
            warnings.append(f"{neg_n} negative mFo-DFc peak(s) (<= -3.5 sigma) in pocket: possible overmodeled atom or wrong occupancy.")

    if lig_rscc is not None and lig_rscc < 0.70:
        verdict = "FAIL"
    elif warnings:
        verdict = "CAUTION"
    else:
        verdict = "PASS"

    span = float(np.max(np.linalg.norm(lig_coords - center, axis=-1))) if len(lig_coords) else 4.0
    half_box = max(8.0, span + float(crop_pad_a))
    cropped_2fofc_b64 = base64.b64encode(_crop_and_encode_ccp4(grid_2fofc, center, half_box)).decode("ascii")
    cropped_fofc_b64 = (
        base64.b64encode(_crop_and_encode_ccp4(grid_fofc, center, half_box)).decode("ascii")
        if grid_fofc is not None
        else None
    )

    return {
        "success": True,
        "verdict": verdict,
        "resolution_a": round(eff_resolution, 2),
        "mtz_columns_used": mtz_columns_used,
        "ligand": {
            "chain": lig_chain_name,
            "resname": lig_res.name if lig_res else None,
            "resnum": lig_res.seqid.num if lig_res else None,
            "num_heavy_atoms": len(lig_atoms),
            "rscc": lig_rscc,
            "rsr": lig_rsr,
            "mean_b_factor": lig_mean_b,
            "pocket_mean_b_factor": pocket_mean_b,
            "b_factor_ratio": b_ratio,
            "low_density_atoms": low_density_atoms,
            "atoms": ligand_atoms_report,
        },
        "pocket_center": [round(float(c), 3) for c in center],
        "pocket_residues": pocket_report,
        "difference_peaks": diff_peaks,
        "warnings": warnings,
        "two_fofc_ccp4_base64": cropped_2fofc_b64,
        "fofc_ccp4_base64": cropped_fofc_b64,
    }
