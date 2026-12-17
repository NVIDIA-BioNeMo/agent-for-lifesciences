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

"""Fast stdlib + NumPy structural and chemical digests for agent tool outputs.

These helpers let tools return compact mechanistic observables (chain/ligand
summaries, bounding boxes, Boltz-2 ensemble pose spread, nearest pocket
contacts, probe-minimum receptor environments, and GenMol pool stats) without
requiring RDKit inside the API container.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np

from api.selections.residues import WATER_RESNAMES
from api.storage.mmcif_loop import atom_site_columns, iter_atom_site_rows

_POLAR_ELEMENTS = frozenset({"N", "O", "S"})
_HYDROPHOBIC_ELEMENTS = frozenset({"C", "S"})
_POLAR_FAMILIES = frozenset({"donor", "acceptor", "cation", "anion", "polar"})
_HYDROPHOBIC_FAMILIES = frozenset({"hydrophobic", "hydrophobe", "aromatic"})

# Matches one heavy-atom token in a SMILES string (bracketed or organic subset),
# skipping hydrogens, bonds, ring digits, stereo markers, and branches.
_SMILES_ATOM_RE = re.compile(
    r"\[(?:\d*)([A-Z][a-z]?|[a-z])[^\]]*\]|(Br|Cl|[BCNOPSFIbcnops])"
)


def _is_hydrogen(element: str, atom_name: str = "") -> bool:
    el = (element or "").strip().upper()
    if el in ("H", "D"):
        return True
    if not el:
        an = (atom_name or "").strip().upper().lstrip("0123456789")
        return an.startswith("H")
    return False


def _parse_pdb_atoms(pdb_text: str) -> list[dict[str, Any]]:
    """Parse ATOM/HETATM heavy atoms from PDB text."""
    atoms: list[dict[str, Any]] = []
    for line in pdb_text.splitlines():
        rec = line[:6].strip()
        if rec not in ("ATOM", "HETATM") or len(line) < 54:
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        chain = line[21:22].strip() or "A"
        resseq = line[22:26].strip()
        element = line[76:78].strip() if len(line) >= 78 else ""
        if not element:
            cleaned = re.sub(r"[^A-Za-z]", "", atom_name)
            element = cleaned[:1].upper() if cleaned else ""
        if _is_hydrogen(element, atom_name):
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        atoms.append(
            {
                "record": rec,
                "atom_name": atom_name,
                "resname": resname,
                "chain": chain,
                "resseq": resseq,
                "element": element.upper(),
                "xyz": (x, y, z),
            }
        )
    return atoms


def _parse_mmcif_atoms(mmcif_text: str) -> list[dict[str, Any]]:
    """Read heavy atoms using the shared atom-site reader, including wrapped rows."""
    idx = {column: pos for pos, column in enumerate(atom_site_columns(mmcif_text))}
    i_group = idx.get("group_PDB")
    i_atom = idx.get("label_atom_id", idx.get("auth_atom_id"))
    i_res = idx.get("label_comp_id", idx.get("auth_comp_id"))
    i_chain = idx.get("auth_asym_id", idx.get("label_asym_id"))
    i_seq = idx.get("auth_seq_id", idx.get("label_seq_id"))
    i_el = idx.get("type_symbol")
    i_x = idx.get("Cartn_x")
    i_y = idx.get("Cartn_y")
    i_z = idx.get("Cartn_z")
    i_model = idx.get("pdbx_PDB_model_num")
    if None in (i_x, i_y, i_z):
        return []

    atoms: list[dict[str, Any]] = []
    first_model: str | None = None
    for parts in iter_atom_site_rows(mmcif_text):
        if i_model is not None:
            mnum = parts[i_model]
            if first_model is None:
                first_model = mnum
            elif mnum != first_model:
                continue
        atom_name = parts[i_atom] if i_atom is not None else ""
        element = parts[i_el] if i_el is not None else ""
        if _is_hydrogen(element, atom_name):
            continue
        try:
            x = float(parts[i_x])
            y = float(parts[i_y])
            z = float(parts[i_z])
        except ValueError:
            continue
        atoms.append({
            "record": parts[i_group] if i_group is not None else "ATOM",
            "atom_name": atom_name,
            "resname": parts[i_res] if i_res is not None else "",
            "chain": parts[i_chain] if i_chain is not None else "A",
            "resseq": parts[i_seq] if i_seq is not None else "1",
            "element": element.upper(),
            "xyz": (x, y, z),
        })
    return atoms


def summarize_structure(text: str, structure_format: str = "pdb") -> dict[str, Any]:
    """Return a compact geometric and compositional summary of a PDB or mmCIF."""
    atoms = (
        _parse_mmcif_atoms(text)
        if structure_format.lower() in ("mmcif", "cif", "pdbx", "annotated_cif")
        else _parse_pdb_atoms(text)
    )
    if not atoms:
        return {"total_heavy_atoms": 0}

    polymer_residues: dict[str, set[tuple[str, str]]] = {}
    ligand_atoms: dict[tuple[str, str, str], int] = {}
    waters: set[tuple[str, str]] = set()
    coords = np.empty((len(atoms), 3), dtype=np.float64)

    for idx, atom in enumerate(atoms):
        coords[idx] = atom["xyz"]
        resname = atom["resname"].upper()
        chain = atom["chain"]
        resseq = atom["resseq"]
        if resname in WATER_RESNAMES:
            waters.add((chain, resseq))
        elif atom["record"] == "ATOM":
            polymer_residues.setdefault(chain, set()).add((resseq, resname))
        else:
            key = (resname, chain, resseq)
            ligand_atoms[key] = ligand_atoms.get(key, 0) + 1

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    dims = maxs - mins
    centroid = coords.mean(axis=0)

    ligands = [
        f"{resname}({chain}:{resseq}, {count} heavy)"
        for (resname, chain, resseq), count in sorted(
            ligand_atoms.items(), key=lambda item: (-item[1], item[0])
        )
    ]

    return {
        "total_heavy_atoms": len(atoms),
        "polymer_chains": {c: len(r) for c, r in sorted(polymer_residues.items())},
        "ligands": ligands,
        "water_count": len(waters),
        "centroid": [round(float(v), 2) for v in centroid],
        "bbox_dims": [round(float(v), 1) for v in dims],
    }


def format_structure_digest(summary: dict[str, Any]) -> str:
    """Render a one-line structural digest for tool responses."""
    if not summary.get("total_heavy_atoms"):
        return ""
    parts: list[str] = []
    chains = summary.get("polymer_chains") or {}
    if chains:
        chain_desc = ", ".join(f"{c} ({n} res)" for c, n in chains.items())
        parts.append(f"chains: {chain_desc}")
    parts.append(f"{summary['total_heavy_atoms']} heavy atoms")
    ligands = summary.get("ligands") or []
    if ligands:
        shown = ", ".join(ligands[:5])
        if len(ligands) > 5:
            shown += f" (+{len(ligands) - 5} more)"
        parts.append(f"ligands: {shown}")
    if summary.get("water_count"):
        parts.append(f"{summary['water_count']} waters")
    dims = summary.get("bbox_dims")
    centroid = summary.get("centroid")
    if dims and centroid:
        parts.append(
            f"box {dims[0]:.1f}x{dims[1]:.1f}x{dims[2]:.1f} A, "
            f"centroid ({centroid[0]:.1f}, {centroid[1]:.1f}, {centroid[2]:.1f})"
        )
    return "; ".join(parts)


def summarize_sdf(sdf_text: str) -> dict[str, Any]:
    """Return a compact compositional and 3D summary of the first SDF molblock."""
    records = [blk for blk in sdf_text.split("$$$$") if blk.strip()]
    first = records[0] if records else sdf_text
    lines = first.splitlines()

    elements: list[str] = []
    coords_list: list[tuple[float, float, float]] = []

    if "V3000" in first:
        in_atom = False
        for line in lines:
            s = line.strip()
            if s.startswith("M  V30 BEGIN ATOM"):
                in_atom = True
                continue
            if s.startswith("M  V30 END ATOM"):
                break
            if in_atom and s.startswith("M  V30"):
                parts = s.split()
                # M V30 idx elem x y z aamap ...
                if len(parts) >= 7:
                    el = parts[3].strip().upper()
                    if el in ("H", "D"):
                        continue
                    try:
                        coords_list.append((float(parts[4]), float(parts[5]), float(parts[6])))
                        elements.append(el)
                    except ValueError:
                        continue
    elif len(lines) >= 4:
        counts = lines[3]
        try:
            natoms = int(counts[:3].strip())
        except ValueError:
            parts = counts.split()
            natoms = int(parts[0]) if parts and parts[0].isdigit() else 0
        for line in lines[4 : 4 + natoms]:
            parts = line.split()
            if len(parts) < 4:
                continue
            el = parts[3].strip()
            if el.upper() in ("H", "D"):
                continue
            try:
                coords_list.append((float(parts[0]), float(parts[1]), float(parts[2])))
                elements.append(el)
            except ValueError:
                continue

    if not coords_list:
        return {"record_count": len(records), "heavy_atoms": 0}

    coords = np.asarray(coords_list, dtype=np.float64)
    centroid = coords.mean(axis=0)
    span = 0.0
    if len(coords) > 1:
        diff = coords[:, None, :] - coords[None, :, :]
        span = float(np.sqrt((diff * diff).sum(axis=-1)).max())

    counts_map = Counter(elements)
    order = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
    ordered_keys = [k for k in order if k in counts_map] + sorted(
        k for k in counts_map if k not in order
    )
    formula = " ".join(f"{k}{counts_map[k]}" for k in ordered_keys)

    return {
        "record_count": len(records),
        "heavy_atoms": len(elements),
        "composition": formula,
        "centroid": [round(float(v), 2) for v in centroid],
        "span_angstrom": round(span, 2),
    }


def format_sdf_digest(summary: dict[str, Any], smiles: str | None = None) -> str:
    """Render a one-line SDF digest for tool responses."""
    parts: list[str] = []
    if smiles:
        parts.append(f"SMILES={smiles}")
    if summary.get("heavy_atoms"):
        parts.append(
            f"{summary['heavy_atoms']} heavy atoms ({summary['composition']})"
        )
    if summary.get("centroid"):
        c = summary["centroid"]
        parts.append(f"centroid ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})")
    if summary.get("span_angstrom"):
        parts.append(f"3D span {summary['span_angstrom']:.1f} A")
    if (summary.get("record_count") or 0) > 1:
        parts.append(f"{summary['record_count']} records in SDF")
    return "; ".join(parts)


def _kabsch_align(mobile: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (R, t) such that mobile @ R + t aligns onto ref."""
    mob_c = mobile.mean(axis=0)
    ref_c = ref.mean(axis=0)
    p = mobile - mob_c
    q = ref - ref_c
    cov = p.T @ q
    u, _, vt = np.linalg.svd(cov)
    d = np.linalg.det(u @ vt)
    diag = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    rot = u @ diag @ vt
    trans = ref_c - mob_c @ rot
    return rot, trans


def _extract_boltz_coords(
    mmcif_text: str, ligand_chains: set[str]
) -> tuple[dict[tuple[str, str], np.ndarray], list[dict[str, Any]], np.ndarray]:
    """Extract (CA map, protein heavy atoms, ligand heavy coords) from an mmCIF."""
    atoms = _parse_mmcif_atoms(mmcif_text)
    ca_map: dict[tuple[str, str], np.ndarray] = {}
    protein_atoms: list[dict[str, Any]] = []
    lig_coords: list[tuple[float, float, float]] = []

    for atom in atoms:
        resname = atom["resname"].upper()
        if resname in WATER_RESNAMES:
            continue
        is_lig = (
            atom["chain"] in ligand_chains
            if ligand_chains
            else atom["record"] == "HETATM"
        )
        if is_lig:
            lig_coords.append(atom["xyz"])
        elif atom["record"] == "ATOM":
            protein_atoms.append(atom)
            if atom["atom_name"] == "CA":
                ca_map[(atom["chain"], atom["resseq"])] = np.asarray(
                    atom["xyz"], dtype=np.float64
                )

    lig_arr = (
        np.asarray(lig_coords, dtype=np.float64)
        if lig_coords
        else np.empty((0, 3), dtype=np.float64)
    )
    return ca_map, protein_atoms, lig_arr


def boltz_pose_diagnostics(
    structures: list[str], ligand_chains: list[str] | None = None
) -> dict[str, Any]:
    """Compute pocket contact snapshot and multi-sample ligand pose spread."""
    if not structures:
        return {}
    lig_set = set(ligand_chains or [])
    ref_ca, ref_prot, ref_lig = _extract_boltz_coords(structures[0], lig_set)
    if len(ref_lig) == 0:
        return {}

    diag: dict[str, Any] = {
        "ligand_heavy_atoms": len(ref_lig),
        "ligand_centroid": [round(float(v), 2) for v in ref_lig.mean(axis=0)],
        "num_samples": len(structures),
    }

    # Closest protein residues within 4.5 A of ligand heavy atoms in top pose
    if ref_prot:
        prot_xyz = np.asarray([a["xyz"] for a in ref_prot], dtype=np.float64)
        # Coarse bounding-box filter before full pairwise distance
        lo = ref_lig.min(axis=0) - 4.6
        hi = ref_lig.max(axis=0) + 4.6
        mask = np.all((prot_xyz >= lo) & (prot_xyz <= hi), axis=1)
        nearby_idx = np.nonzero(mask)[0]
        res_min: dict[tuple[str, str, str], float] = {}
        if len(nearby_idx) > 0:
            near_xyz = prot_xyz[nearby_idx]
            dists = np.sqrt(
                ((near_xyz[:, None, :] - ref_lig[None, :, :]) ** 2).sum(axis=-1)
            ).min(axis=1)
            for pos, dist in zip(nearby_idx, dists):
                if dist <= 4.5:
                    a = ref_prot[pos]
                    key = (a["resname"], a["resseq"], a["chain"])
                    prev = res_min.get(key)
                    if prev is None or dist < prev:
                        res_min[key] = float(dist)
        closest = sorted(res_min.items(), key=lambda item: item[1])[:8]
        diag["nearest_residues"] = [
            {
                "residue": f"{rn}{rs}",
                "chain": ch,
                "min_distance": round(d, 2),
            }
            for (rn, rs, ch), d in closest
        ]

    # Multi-sample ligand pose spread after CA Kabsch alignment onto sample 1
    if len(structures) > 1 and len(ref_ca) >= 3:
        rmsds: list[float] = []
        centroid_shifts: list[float] = []
        ref_centroid = ref_lig.mean(axis=0)
        for sample_mmcif in structures[1:]:
            s_ca, _, s_lig = _extract_boltz_coords(sample_mmcif, lig_set)
            if len(s_lig) == 0:
                continue
            shared = [k for k in ref_ca if k in s_ca]
            if len(shared) < 3:
                continue
            mob_pts = np.asarray([s_ca[k] for k in shared], dtype=np.float64)
            ref_pts = np.asarray([ref_ca[k] for k in shared], dtype=np.float64)
            rot, trans = _kabsch_align(mob_pts, ref_pts)
            aligned_lig = s_lig @ rot + trans
            shift = float(np.linalg.norm(aligned_lig.mean(axis=0) - ref_centroid))
            centroid_shifts.append(shift)
            if len(aligned_lig) == len(ref_lig):
                diff = aligned_lig - ref_lig
                rmsds.append(float(np.sqrt((diff * diff).sum(axis=1).mean())))
        if rmsds:
            diag["median_ligand_rmsd"] = round(float(np.median(rmsds)), 2)
            diag["max_ligand_rmsd"] = round(float(np.max(rmsds)), 2)
        if centroid_shifts:
            diag["max_centroid_shift"] = round(float(np.max(centroid_shifts)), 2)

    return diag


def format_boltz_pose_diagnostics(diag: dict[str, Any]) -> str:
    """Format Boltz-2 pose spread and pocket contact snapshot lines."""
    if not diag:
        return ""
    lines: list[str] = []
    nearest = diag.get("nearest_residues") or []
    if nearest:
        shown = ", ".join(
            f"{r['residue']}({r['chain']}) {r['min_distance']:.1f} A" for r in nearest
        )
        lines.append(f"- Top pose pocket contacts (<4.5 A): {shown}")
    if "median_ligand_rmsd" in diag:
        med = diag["median_ligand_rmsd"]
        mx = diag["max_ligand_rmsd"]
        n = diag.get("num_samples", 0)
        line = (
            f"- Ensemble ligand pose spread ({n} samples, CA-aligned to sample 1): "
            f"median RMSD {med:.2f} A, max {mx:.2f} A"
        )
        if med > 2.0 or mx > 3.5:
            line += (
                " -- high pose spread across samples; run plip_interactions on all "
                "samples or align_to_reference before trusting the binding mode or "
                "folding another candidate"
            )
        lines.append(line)
    elif "max_centroid_shift" in diag:
        lines.append(
            f"- Ensemble ligand centroid spread: max {diag['max_centroid_shift']:.2f} A"
        )
    return "\n".join(lines)


def annotate_probe_minima(
    receptor_pdb: str, minima: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Annotate each probe minimum with burial count and nearest receptor atoms."""
    if not minima:
        return []
    prot = [a for a in _parse_pdb_atoms(receptor_pdb) if a["record"] == "ATOM"]
    if not prot:
        return [dict(m) for m in minima]

    xyz = np.asarray([a["xyz"] for a in prot], dtype=np.float64)
    annotated: list[dict[str, Any]] = []
    for m in minima:
        entry = dict(m)
        x, y, z = float(m["x"]), float(m["y"]), float(m["z"])
        entry["coords"] = [round(x, 3), round(y, 3), round(z, 3)]
        pt = np.asarray([x, y, z], dtype=np.float64)
        dists = np.sqrt(((xyz - pt) ** 2).sum(axis=1))
        within_5 = np.nonzero(dists <= 5.0)[0]
        burial_res = {(prot[i]["chain"], prot[i]["resseq"]) for i in within_5}
        entry["burial_residues_5A"] = len(burial_res)
        entry["nearest_protein_dist"] = round(float(dists.min()), 2)

        fam = str(m.get("family") or "").lower()
        preferred = (
            _POLAR_ELEMENTS
            if fam in _POLAR_FAMILIES
            else _HYDROPHOBIC_ELEMENTS
            if fam in _HYDROPHOBIC_FAMILIES
            else frozenset()
        )
        within_45 = np.nonzero(dists <= 4.5)[0]
        order = within_45[np.argsort(dists[within_45])]

        def _pick(
            indices: np.ndarray, filter_els: frozenset[str], dist_arr: np.ndarray = dists
        ) -> list[dict[str, Any]]:
            picked: list[dict[str, Any]] = []
            seen_res: set[tuple[str, str, str]] = set()
            for idx in indices:
                a = prot[idx]
                if filter_els and a["element"] not in filter_els:
                    continue
                key = (a["chain"], a["resseq"], a["atom_name"])
                if key in seen_res:
                    continue
                seen_res.add(key)
                picked.append(
                    {
                        "residue": f"{a['resname']}{a['resseq']}",
                        "chain": a["chain"],
                        "atom": a["atom_name"],
                        "element": a["element"],
                        "distance": round(float(dist_arr[idx]), 2),
                    }
                )
                if len(picked) >= 3:
                    break
            return picked

        contacts = _pick(order, preferred) if preferred else []
        if not contacts:
            contacts = _pick(order, frozenset())
        entry["nearest_contacts"] = contacts
        annotated.append(entry)
    return annotated


def _estimate_smiles_heavy_atoms(smiles: str) -> int:
    count = 0
    for bracket_el, organic_el in _SMILES_ATOM_RE.findall(smiles):
        token = bracket_el or organic_el
        if token and token.upper() not in ("H", "D"):
            count += 1
    return count


def genmol_pool_stats(
    ranked: list[tuple[str, float]], safe_input: str | None = None
) -> dict[str, Any]:
    """Compute lightweight pool health statistics on GenMol outputs."""
    if not ranked:
        return {}
    smiles_list = [s for s, _ in ranked]
    scores = [float(sc) for _, sc in ranked]
    heavy = [_estimate_smiles_heavy_atoms(s) for s in smiles_list]
    unique_count = len(set(smiles_list))

    stats: dict[str, Any] = {
        "total": len(ranked),
        "unique": unique_count,
        "score_min": round(min(scores), 4),
        "score_median": round(float(np.median(scores)), 4),
        "score_max": round(max(scores), 4),
        "heavy_atoms_min": int(min(heavy)),
        "heavy_atoms_median": round(float(np.median(heavy))),
        "heavy_atoms_max": int(max(heavy)),
    }
    if safe_input:
        cleaned_input = re.sub(r"\[\*\{[^}]*\}\]", "", safe_input)
        stats["input_heavy_atoms"] = _estimate_smiles_heavy_atoms(cleaned_input)
    return stats


def format_genmol_pool_stats(stats: dict[str, Any], scoring: str) -> str:
    """Format a compact GenMol pool health summary."""
    if not stats:
        return ""
    line = (
        f"Pool health: {stats['unique']} unique / {stats['total']} total; "
        f"heavy atoms min={stats['heavy_atoms_min']}, "
        f"median={stats['heavy_atoms_median']}, max={stats['heavy_atoms_max']}; "
        f"{scoring} range {stats['score_min']:.3f}..{stats['score_max']:.3f} "
        f"(median {stats['score_median']:.3f})."
    )
    in_ha = stats.get("input_heavy_atoms")
    if in_ha and stats["heavy_atoms_median"] <= in_ha + 2:
        line += (
            f" Warning: median output size ({stats['heavy_atoms_median']} heavy atoms) "
            f"barely exceeds the unmasked input ({in_ha}); check fragment retention "
            "and size distribution in python_execute before forwarding."
        )
    return line
