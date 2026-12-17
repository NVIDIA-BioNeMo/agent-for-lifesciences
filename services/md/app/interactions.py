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

"""ProLIF protein-ligand interaction persistence & dynamic water-bridge analysis."""

from __future__ import annotations

import logging
from pathlib import Path
import re
import tempfile
from typing import Any, Optional

import numpy as np

from .prep import parse_residue_map_remarks

logger = logging.getLogger(__name__)

WATER_RESNAMES = frozenset({"HOH", "WAT", "H2O", "TIP3", "SOL"})
ION_RESNAMES = frozenset({"NA", "CL", "K", "LI", "RB", "CS", "F", "BR", "IOD"})
STANDARD_PROTEIN = frozenset(
    {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID", "HIE", "HIP",
        "ILE", "LEU", "LYS", "LYN", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "ASH", "GLH", "CYX", "CYM", "ACE", "NME",
    }
)
AROMATIC_RESNAMES = frozenset({"PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP"})
CATIONIC_RESNAMES = frozenset({"ARG", "LYS", "HIP"})
ANIONIC_RESNAMES = frozenset({"ASP", "GLU"})
METALS = frozenset({"ZN", "MG", "CA", "FE", "FE2", "MN", "CU", "CO", "NI"})

HBOND_CUTOFF_A = 3.5
HYDROPHOBIC_CUTOFF_A = 4.2
SALT_BRIDGE_CUTOFF_A = 4.5
PI_CUTOFF_A = 5.0
WATER_BRIDGE_CUTOFF_A = 3.5


def _detect_ligand_resname(top: Any, requested: Optional[str] = None) -> str:
    if requested:
        req_u = requested.strip().upper()
        for res in top.residues:
            if res.name.upper() == req_u:
                return res.name
        raise ValueError(f"Ligand residue {requested!r} not found in topology.")

    candidates = [
        res
        for res in top.residues
        if res.name.upper() not in STANDARD_PROTEIN
        and res.name.upper() not in WATER_RESNAMES
        and res.name.upper() not in ION_RESNAMES
        and res.name.upper() not in METALS
        and sum(1 for a in res.atoms if a.element and a.element.symbol != "H") >= 3
    ]
    if not candidates:
        raise ValueError("No small-molecule ligand residue found in topology.")
    # Pick largest non-protein heterogen
    best = max(candidates, key=lambda r: r.n_atoms)
    return best.name


def _build_resmap_remappers(
    topology_pdb: str,
    top: Any,
) -> tuple[dict[int, str], dict[tuple[str, int, str], str], dict[tuple[str, int], str]]:
    """Build lookup tables mapping MDTraj / ProLIF residue identifiers back to original PDB labels."""
    resmap = parse_residue_map_remarks(topology_pdb)
    if not resmap:
        return {}, {}, {}

    by_idx: dict[int, str] = {}
    by_chain_seq_name: dict[tuple[str, int, str], str] = {}
    by_name_seq: dict[tuple[str, int], str] = {}
    for res in top.residues:
        orig = resmap.get(res.index)
        if orig is None:
            continue
        orig_chain, orig_seq, orig_ins = orig
        orig_label = f"{orig_chain}:{res.name}{orig_seq}{orig_ins}"
        by_idx[res.index] = orig_label
        chain_id = (res.chain.chain_id or "").strip() or f"C{res.chain.index}"
        by_chain_seq_name[(chain_id, int(res.resSeq), res.name.upper())] = orig_label
        by_name_seq[(res.name.upper(), int(res.resSeq))] = orig_label
    return by_idx, by_chain_seq_name, by_name_seq


_PROLIF_RES_RE = re.compile(r"^([A-Za-z0-9]+?)(-?\d+)(?:\.([A-Za-z0-9_]+))?$")
_MDTRAJ_RES_RE = re.compile(r"^([^:]+):([A-Za-z0-9]+?)(-?\d+)$")


def _remap_residue_label(
    label: str,
    by_chain_seq_name: dict[tuple[str, int, str], str],
    by_name_seq: dict[tuple[str, int], str],
) -> str:
    """Remap a ProLIF ('ASP1.A') or MDTraj ('A:ASP1') residue label using REMARK 400 AEVOM_RESMAP."""
    if not by_chain_seq_name and not by_name_seq:
        return label
    m = _MDTRAJ_RES_RE.match(label.strip())
    if m:
        ch, rname, seq_s = m.group(1), m.group(2).upper(), int(m.group(3))
        return by_chain_seq_name.get((ch, seq_s, rname)) or by_name_seq.get((rname, seq_s)) or label
    m = _PROLIF_RES_RE.match(label.strip())
    if m:
        rname, seq_s, ch = m.group(1).upper(), int(m.group(2)), (m.group(3) or "").strip()
        if ch:
            hit = by_chain_seq_name.get((ch, seq_s, rname))
            if hit:
                return hit
        return by_name_seq.get((rname, seq_s)) or label
    return label


def _build_ligand_rdkit_template(ligand_sdf: str, n_lig_atoms: int) -> Optional[Any]:
    """Parse an SDF molblock into an RDKit molecule template for bond-order preservation."""
    try:
        from rdkit import Chem

        mol = Chem.MolFromMolBlock(ligand_sdf, removeHs=False, sanitize=True)
        if mol is None:
            mol = Chem.MolFromMolBlock(ligand_sdf, removeHs=False, sanitize=False)
            if mol is not None:
                Chem.SanitizeMol(mol)
        if mol is None:
            return None
        if mol.GetNumAtoms() == n_lig_atoms:
            return mol
        no_h = Chem.RemoveHs(mol)
        if no_h.GetNumAtoms() == n_lig_atoms:
            return no_h
        return mol
    except Exception as exc:
        logger.warning("Could not parse ligand_sdf template for ProLIF (%s)", exc)
        return None


def _try_prolif(
    top_path: Path,
    traj_path: Path,
    ligand_resname: str,
    stride: int,
    *,
    ligand_sdf: Optional[str] = None,
) -> tuple[Optional[dict[str, dict[str, float]]], list[str]]:
    """Run ProLIF interaction fingerprint on a PBC-imaged trajectory when prolif + MDAnalysis are available.

    When ``ligand_sdf`` is supplied, transfers exact bond orders, aromaticity, and formal
    charges from the SDF template onto each trajectory frame rather than relying on
    MDAnalysis single-bond ``guess_bonds()``.
    """
    warnings: list[str] = []
    try:
        import MDAnalysis as mda
        import prolif as plf
    except ImportError:
        return None, warnings

    try:
        u = mda.Universe(str(top_path), str(traj_path))
        if not hasattr(u, "bonds") or len(u.bonds) == 0:
            try:
                u.atoms.guess_bonds()
            except Exception:
                pass
        lig = u.select_atoms(f"resname {ligand_resname}")
        prot = u.select_atoms(
            f"protein and not (resname {ligand_resname}) and byres around 8.0 group lig",
            lig=lig,
        )
        if len(lig) == 0 or len(prot) == 0:
            return None, warnings

        available = set(plf.Fingerprint.list_available())
        desired = [
            "HBDonor",
            "HBAcceptor",
            "Hydrophobic",
            "PiStacking",
            "PiCation",
            "CationPi",
            "Anionic",
            "Cationic",
            "XBAcceptor",
            "XBDonor",
            "MetalAcceptor",
            "MetalDonor",
        ]
        interactions = [name for name in desired if name in available]
        fp = plf.Fingerprint(interactions=interactions)
        traj_slice = u.trajectory[::stride]

        tmpl = _build_ligand_rdkit_template(ligand_sdf, len(lig)) if ligand_sdf else None
        if tmpl is not None:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            from rdkit.Geometry import Point3D

            frame_counts: dict[tuple[str, str], int] = {}
            n_frames = 0
            exact_atom_order = tmpl.GetNumAtoms() == len(lig)
            tmpl_no_h = Chem.RemoveHs(tmpl)
            for _ts in traj_slice:
                n_frames += 1
                if exact_atom_order:
                    frame_mol = Chem.Mol(tmpl)
                    conf = Chem.Conformer(frame_mol.GetNumAtoms())
                    for idx, pos in enumerate(lig.positions):
                        conf.SetAtomPosition(idx, Point3D(float(pos[0]), float(pos[1]), float(pos[2])))
                    frame_mol.RemoveAllConformers()
                    frame_mol.AddConformer(conf, assignId=True)
                    lmol = plf.Molecule.from_rdkit(frame_mol, resname=ligand_resname)
                else:
                    raw_rd = lig.convert_to("RDKIT", NoImplicit=False)
                    try:
                        raw_rd = AllChem.AssignBondOrdersFromTemplate(tmpl_no_h, raw_rd)
                    except Exception:
                        pass
                    lmol = plf.Molecule.from_rdkit(raw_rd, resname=ligand_resname)
                pmol = plf.Molecule.from_mda(prot, NoImplicit=False)
                ifp = fp.generate(lmol, pmol, return_atoms=False)
                for (_lig_id, prot_id), imap in ifp.items():
                    prot_res = str(prot_id)
                    for itype, active in imap.items():
                        if active:
                            key = (prot_res, str(itype))
                            frame_counts[key] = frame_counts.get(key, 0) + 1
            out: dict[str, dict[str, float]] = {}
            for (prot_res, itype), cnt in frame_counts.items():
                occ = cnt / max(1, n_frames)
                if occ > 0:
                    out.setdefault(prot_res, {})[itype] = round(occ, 4)
            return out, warnings

        if not ligand_sdf:
            warnings.append(
                "No ligand_sdf_ref provided: ProLIF inferred ligand connectivity from PDB coordinates "
                "(guess_bonds), which may under-detect aromatic pi-stacking and charged interactions. "
                "Pass ligand_sdf_ref (e.g., ligands_ref from md_equilibrate) for exact bond orders."
            )
        else:
            warnings.append(
                "Provided ligand_sdf could not be parsed as an RDKit template; fell back to coordinate-inferred bonds."
            )

        n_jobs = 1 if len(traj_slice) < 64 else None
        fp.run(traj_slice, lig, prot, progress=False, n_jobs=n_jobs)
        df = fp.to_dataframe()
        if df.empty:
            return {}, warnings
        n_frames = len(df)
        out = {}
        for col in df.columns:
            # MultiIndex: (ligand, protein, interaction)
            prot_res = str(col[1])
            itype = str(col[2])
            occ = float(df[col].sum()) / max(1, n_frames)
            if occ > 0:
                out.setdefault(prot_res, {})[itype] = round(occ, 4)
        return out, warnings
    except Exception as exc:
        logger.info("ProLIF direct path skipped (%s); using geometric fallback.", exc)
        return None, warnings


AROMATIC_RING_ATOMS = frozenset({"CG", "CD1", "CD2", "CE1", "CE2", "CZ", "NE1", "CE3", "CZ2", "CZ3", "CH2", "ND1", "NE2"})
CHARGED_SIDECHAIN_ATOMS = frozenset({"NH1", "NH2", "NE", "NZ", "OD1", "OD2", "OE1", "OE2", "ND1", "NE2"})


def _elem_upper(atom: Any) -> str:
    return atom.element.symbol.upper() if getattr(atom, "element", None) is not None else ""


def _geometric_interactions_and_bridges(
    traj: Any,
    ligand_resname: str,
    stride: int = 1,
    min_occupancy: float = 0.05,
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]], int]:
    """Vectorized MDTraj contact + dynamic water-bridge persistence analyzer."""
    top = traj.topology
    frames = range(0, traj.n_frames, max(1, stride))
    n_eval = len(frames)
    if n_eval == 0:
        return {}, [], 0

    lig_res = next(r for r in top.residues if r.name == ligand_resname)
    lig_heavy = np.array([a.index for a in lig_res.atoms if _elem_upper(a) not in ("", "H")], dtype=int)
    # Exclude organic F from H-bond/metal polar sets (organic fluorine is a very weak acceptor)
    lig_polar = np.array([a.index for a in lig_res.atoms if _elem_upper(a) in ("N", "O", "S")], dtype=int)
    lig_hbond = np.array([a.index for a in lig_res.atoms if _elem_upper(a) in ("N", "O")], dtype=int)
    lig_carbon = np.array([a.index for a in lig_res.atoms if _elem_upper(a) == "C"], dtype=int)
    lig_hal = np.array([a.index for a in lig_res.atoms if _elem_upper(a) in ("CL", "BR", "I")], dtype=int)

    water_o = np.array(
        [
            a.index
            for r in top.residues
            if r.name.upper() in WATER_RESNAMES
            for a in r.atoms
            if _elem_upper(a) == "O"
        ],
        dtype=int,
    )

    # Pre-index pocket protein/metal residues within 10 A of ligand in frame 0
    xyz0 = traj.xyz[0] * 10.0
    lig0 = xyz0[lig_heavy]
    pocket_residues: list[dict[str, Any]] = []
    for res in top.residues:
        rname = res.name.upper()
        if res.index == lig_res.index or rname in WATER_RESNAMES or rname in ION_RESNAMES:
            continue
        heavy = np.array([a.index for a in res.atoms if _elem_upper(a) not in ("", "H")], dtype=int)
        if heavy.size == 0:
            continue
        dmin = float(np.linalg.norm(xyz0[heavy][:, None, :] - lig0[None, :, :], axis=-1).min())
        if dmin > 10.0:
            continue
        chain_id = (res.chain.chain_id or "").strip() or f"C{res.chain.index}"
        label = f"{chain_id}:{res.name}{res.resSeq}"
        polar = np.array([a.index for a in res.atoms if _elem_upper(a) in ("N", "O")], dtype=int)
        charged_sc = np.array(
            [a.index for a in res.atoms if a.name.strip().upper() in CHARGED_SIDECHAIN_ATOMS],
            dtype=int,
        )
        carbon = np.array([a.index for a in res.atoms if _elem_upper(a) == "C"], dtype=int)
        arom_ring = np.array(
            [a.index for a in res.atoms if a.name.strip().upper() in AROMATIC_RING_ATOMS],
            dtype=int,
        )
        pocket_residues.append(
            {
                "label": label,
                "resname": rname,
                "heavy": heavy,
                "polar": polar,
                "charged_sc": charged_sc,
                "carbon": carbon,
                "arom_ring": arom_ring,
                "is_metal": rname in METALS,
                "is_aromatic": rname in AROMATIC_RESNAMES,
                "is_charged": rname in (CATIONIC_RESNAMES | ANIONIC_RESNAMES),
            }
        )

    counts: dict[str, dict[str, int]] = {}
    bridge_counts: dict[str, int] = {}

    for f in frames:
        xyz = traj.xyz[f] * 10.0
        lp = xyz[lig_polar] if lig_polar.size else np.empty((0, 3))
        lhb = xyz[lig_hbond] if lig_hbond.size else np.empty((0, 3))
        lc = xyz[lig_carbon] if lig_carbon.size else np.empty((0, 3))
        lh = xyz[lig_hal] if lig_hal.size else np.empty((0, 3))

        # Waters currently H-bonded to ligand N/O polar atoms
        lig_bound_waters = np.empty((0, 3))
        if water_o.size > 0 and lhb.size > 0:
            wo = xyz[water_o]
            d_wl = np.linalg.norm(wo[:, None, :] - lhb[None, :, :], axis=-1).min(axis=1)
            lig_bound_waters = wo[d_wl <= WATER_BRIDGE_CUTOFF_A]

        for pr in pocket_residues:
            lbl = pr["label"]
            if pr["is_metal"] and lp.size > 0:
                dm = np.linalg.norm(xyz[pr["heavy"]][:, None, :] - lp[None, :, :], axis=-1).min()
                if dm <= 2.8:
                    counts.setdefault(lbl, {})["MetalAcceptor"] = counts.setdefault(lbl, {}).get("MetalAcceptor", 0) + 1
                continue

            if pr["polar"].size > 0 and lhb.size > 0:
                dp = np.linalg.norm(xyz[pr["polar"]][:, None, :] - lhb[None, :, :], axis=-1).min()
                if dp <= HBOND_CUTOFF_A:
                    counts.setdefault(lbl, {})["HBond"] = counts.setdefault(lbl, {}).get("HBond", 0) + 1
            if pr["is_charged"] and pr["charged_sc"].size > 0 and lhb.size > 0:
                dsb = np.linalg.norm(xyz[pr["charged_sc"]][:, None, :] - lhb[None, :, :], axis=-1).min()
                if dsb <= SALT_BRIDGE_CUTOFF_A:
                    counts.setdefault(lbl, {})["SaltBridge"] = counts.setdefault(lbl, {}).get("SaltBridge", 0) + 1

            if pr["carbon"].size > 0 and lc.size > 0:
                dc = np.linalg.norm(xyz[pr["carbon"]][:, None, :] - lc[None, :, :], axis=-1).min()
                if dc <= HYDROPHOBIC_CUTOFF_A:
                    counts.setdefault(lbl, {})["Hydrophobic"] = counts.setdefault(lbl, {}).get("Hydrophobic", 0) + 1
            if pr["is_aromatic"] and pr["arom_ring"].size > 0 and lc.size > 0:
                dpi = np.linalg.norm(xyz[pr["arom_ring"]][:, None, :] - lc[None, :, :], axis=-1).min()
                if dpi <= PI_CUTOFF_A:
                    counts.setdefault(lbl, {})["PiStacking"] = counts.setdefault(lbl, {}).get("PiStacking", 0) + 1

            if pr["polar"].size > 0 and lh.size > 0:
                dhal = np.linalg.norm(xyz[pr["polar"]][:, None, :] - lh[None, :, :], axis=-1).min()
                if dhal <= 3.7:
                    counts.setdefault(lbl, {})["Halogen"] = counts.setdefault(lbl, {}).get("Halogen", 0) + 1

            # Water-mediated bridge: same water within 3.5 A of both ligand polar and residue polar
            if lig_bound_waters.size > 0 and pr["polar"].size > 0:
                d_wp = np.linalg.norm(lig_bound_waters[:, None, :] - xyz[pr["polar"]][None, :, :], axis=-1).min()
                if d_wp <= WATER_BRIDGE_CUTOFF_A:
                    bridge_counts[lbl] = bridge_counts.get(lbl, 0) + 1

    interactions: dict[str, dict[str, float]] = {
        lbl: {itype: round(cnt / n_eval, 4) for itype, cnt in sorted(imap.items())}
        for lbl, imap in sorted(counts.items())
    }
    water_bridges = [
        {
            "residue": lbl,
            "occupancy": round(cnt / n_eval, 4),
            "frames": cnt,
            "total_frames": n_eval,
        }
        for lbl, cnt in sorted(bridge_counts.items(), key=lambda kv: -kv[1])
        if (cnt / n_eval) >= min_occupancy
    ]
    return interactions, water_bridges, n_eval


def analyze_trajectory_interactions(
    topology_pdb: str,
    trajectory_bytes: Optional[bytes],
    trajectory_format: str,
    *,
    ligand_resname: Optional[str] = None,
    ligand_sdf: Optional[str] = None,
    stride: int = 1,
    min_occupancy: float = 0.05,
    trajectory_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Compute ProLIF protein-ligand interaction frequencies and dynamic water bridges."""
    import mdtraj as md

    ext = trajectory_format.lower().lstrip(".")
    if ext not in ("xtc", "dcd", "pdb"):
        raise ValueError(f"Unsupported trajectory format {trajectory_format!r}")
    if trajectory_path is None and trajectory_bytes is None:
        raise ValueError("Either trajectory_bytes or trajectory_path must be provided.")

    eff_stride = max(1, int(stride))
    with tempfile.TemporaryDirectory(prefix="aevom_prolif_") as tmp:
        tmp_dir = Path(tmp)
        top_path = tmp_dir / "topology.pdb"
        top_path.write_text(topology_pdb)
        if trajectory_path is not None:
            traj_path = Path(trajectory_path)
        else:
            traj_path = tmp_dir / f"trajectory.{ext}"
            traj_path.write_bytes(trajectory_bytes or b"")

        traj = (
            md.load(str(traj_path), top=str(top_path), stride=eff_stride)
            if ext != "pdb"
            else md.load_pdb(str(traj_path), stride=eff_stride)
        )
        pbc_imaged = False
        if getattr(traj, "unitcell_vectors", None) is not None:
            try:
                traj = traj.image_molecules(inplace=False)
                pbc_imaged = True
            except Exception as exc:
                logger.warning("PBC image_molecules failed (%s); using raw coordinates.", exc)
        lig_name = _detect_ligand_resname(traj.topology, ligand_resname)

        # Write PBC-imaged, strided trajectory to disk so ProLIF reads imaged coordinates (never PBC-split)
        prolif_traj_path = traj_path
        prolif_stride = eff_stride
        if pbc_imaged or eff_stride > 1:
            imaged_path = tmp_dir / f"imaged.{ext}"
            try:
                if ext == "pdb":
                    traj.save_pdb(str(imaged_path))
                else:
                    traj.save(str(imaged_path))
                prolif_traj_path = imaged_path
                prolif_stride = 1
            except Exception as exc:
                logger.warning("Could not serialize imaged trajectory for ProLIF (%s); using input file.", exc)

        prolif_map, warnings = _try_prolif(
            top_path,
            prolif_traj_path,
            lig_name,
            prolif_stride,
            ligand_sdf=ligand_sdf,
        )
        # traj is already strided on load, so pass stride=1 to geometric analysis
        geom_map, water_bridges, n_eval = _geometric_interactions_and_bridges(
            traj, lig_name, stride=1, min_occupancy=min_occupancy
        )
        _, by_chain_seq_name, by_name_seq = _build_resmap_remappers(topology_pdb, traj.topology)

    engine = "prolif" if prolif_map is not None else "mdtraj_geometric"
    raw_map = prolif_map if prolif_map is not None else geom_map
    resmap_applied = bool(by_chain_seq_name or by_name_seq)

    # Remap residue labels back to original PDB chain/resnum/insertion-code via REMARK 400 AEVOM_RESMAP
    residue_contacts: list[dict[str, Any]] = []
    for res_label, itypes in raw_map.items():
        filtered = {k: v for k, v in itypes.items() if v >= min_occupancy}
        if not filtered:
            continue
        remapped_label = _remap_residue_label(res_label, by_chain_seq_name, by_name_seq)
        residue_contacts.append(
            {
                "residue": remapped_label,
                "max_occupancy": round(max(filtered.values()), 4),
                "interactions": filtered,
            }
        )
    residue_contacts.sort(key=lambda r: -r["max_occupancy"])

    remapped_bridges = [
        {
            **w,
            "residue": _remap_residue_label(w["residue"], by_chain_seq_name, by_name_seq),
        }
        for w in water_bridges
    ]

    return {
        "success": True,
        "engine": engine,
        "ligand_resname": lig_name,
        "frames_analyzed": n_eval,
        "stride": max(1, stride),
        "pbc_imaged": pbc_imaged,
        "resmap_applied": resmap_applied,
        "warnings": warnings,
        "residue_contacts": residue_contacts,
        "water_bridges": remapped_bridges,
        "persistent_contacts": [r for r in residue_contacts if r["max_occupancy"] >= 0.5],
        "persistent_water_bridges": [w for w in remapped_bridges if w["occupancy"] >= 0.3],
    }
