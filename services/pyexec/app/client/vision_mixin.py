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

"""Programmatic 3D vision primitives for the sandbox ``aevom`` client.

Implements quantitative equivalents of expert visual pose inspection criteria
(Fischer, Smiesko, Sellner, & Lill, J. Med. Chem. 2021, 64, 2489-2500):
- ``inspect_pose``: Shrake-Rupley SASA burial & solvent-exposed hydrophobes,
  unfilled subpockets, unsatisfied buried polar atoms (ligand + protein),
  backbone vs. sidechain and buried vs. exposed H-bonds/salt bridges,
  hydrophilic-hydrophobic mismatch, electrostatic repulsion, metal/water
  proximity, twisted amides/esters, out-of-plane substituents, clashes, and
  MMFF94s internal strain.
- ``pocket_profile``: apo/holo pocket lining residues, backbone vs. sidechain
  buried polar anchors, hydrophobic patches, metals/waters, and open rays.
- ``corridor_residues``: steric walls, polar H-bond opportunities, and
  hydrophobic lining along a linker corridor or growth vector.
- ``pose_drift``: Kabsch-aligned fragment substructure / MCS core RMSD and
  multi-pose consensus spread across PDB or mmCIF complexes.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .errors import AevomError
from .smiles_diag import describe_molecule

_WATER_RESNAMES = frozenset({"HOH", "WAT", "DOD", "H2O", "TIP", "TIP3", "SOL"})
_METAL_ELEMENTS = frozenset(
    {"ZN", "MG", "FE", "MN", "CA", "CU", "CO", "NI", "NA", "K", "CD", "HG", "PT"}
)
_COFACTOR_RESNAMES = frozenset(
    {"HEM", "HEC", "HEA", "FAD", "FMN", "NAD", "NAP", "NDP", "ADP", "ATP", "GDP", "GTP", "SAH", "SAM"}
)
_BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})
_BACKBONE_POLAR = frozenset({"N", "O", "OXT"})
_POLAR_ELEMENTS = frozenset({"N", "O", "S"})
_APOLAR_ELEMENTS = frozenset({"C", "S", "F", "CL", "BR", "I"})
_POSITIVE_PROT_ATOMS = {
    ("LYS", "NZ"),
    ("ARG", "NH1"),
    ("ARG", "NH2"),
    ("ARG", "NE"),
    ("HIS", "ND1"),
    ("HIS", "NE2"),
}
_NEGATIVE_PROT_ATOMS = {
    ("ASP", "OD1"),
    ("ASP", "OD2"),
    ("GLU", "OE1"),
    ("GLU", "OE2"),
}
_RESIDUE_CATEGORY = {
    "ALA": "hydrophobic", "VAL": "hydrophobic", "LEU": "hydrophobic",
    "ILE": "hydrophobic", "MET": "hydrophobic", "PRO": "hydrophobic",
    "GLY": "neutral",
    "PHE": "aromatic", "TRP": "aromatic", "TYR": "aromatic",
    "SER": "polar", "THR": "polar", "ASN": "polar", "GLN": "polar", "CYS": "polar",
    "ASP": "charged_neg", "GLU": "charged_neg",
    "LYS": "charged_pos", "ARG": "charged_pos", "HIS": "polar",
}
_VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "CL": 1.75, "BR": 1.85, "I": 1.98,
}


def _kabsch_align(mobile: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(R, t)`` such that ``mobile @ R + t`` aligns onto ``ref``."""
    mob_c = mobile.mean(axis=0)
    ref_c = ref.mean(axis=0)
    p = mobile - mob_c
    q = ref - ref_c
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.linalg.det(u @ vt)
    diag = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    rot = u @ diag @ vt
    trans = ref_c - mob_c @ rot
    return rot, trans


def _fibonacci_sphere(n: int = 42) -> np.ndarray:
    """Deterministic unit vectors roughly evenly distributed on the unit sphere."""
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return np.stack(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)],
        axis=1,
    )


def _compute_sasa_array(
    coords: np.ndarray,
    elements: list[str],
    probe_radius: float = 1.4,
    point_number: int = 100,
) -> np.ndarray:
    """Compute per-atom Shrake-Rupley SASA (A^2) via biotite, with NumPy fallback."""
    if len(coords) == 0:
        return np.zeros(0, dtype=np.float64)
    try:
        import biotite.structure as struc

        arr = struc.AtomArray(len(coords))
        arr.coord = np.asarray(coords, dtype=np.float32)
        arr.element = np.array(
            [
                (el[:1].upper() + el[1:].lower()) if el else "C"
                for el in elements
            ],
            dtype="U2",
        )
        arr.atom_name = arr.element
        arr.res_name = np.full(len(coords), "UNK", dtype="U3")
        arr.res_id = np.ones(len(coords), dtype=int)
        arr.chain_id = np.full(len(coords), "A", dtype="U1")
        sasa = struc.sasa(
            arr, probe_radius=probe_radius, point_number=point_number, vdw_radii="Single"
        )
        sasa = np.nan_to_num(np.asarray(sasa, dtype=np.float64), nan=0.0)
        return sasa
    except Exception:
        # Pure-NumPy Shrake-Rupley fallback (64 sphere points)
        sphere = _fibonacci_sphere(64)
        radii = np.array(
            [_VDW_RADII.get((el or "C").upper(), 1.70) + probe_radius for el in elements],
            dtype=np.float64,
        )
        out = np.zeros(len(coords), dtype=np.float64)
        for i in range(len(coords)):
            d = np.linalg.norm(coords - coords[i], axis=1)
            nbrs = np.nonzero((d > 1e-6) & (d < radii[i] + radii))[0]
            if len(nbrs) == 0:
                out[i] = 4.0 * math.pi * radii[i] ** 2
                continue
            pts = coords[i] + radii[i] * sphere
            dist_sq = ((pts[:, None, :] - coords[nbrs][None, :, :]) ** 2).sum(axis=-1)
            exposed = np.all(dist_sq >= (radii[nbrs] ** 2)[None, :], axis=1)
            out[i] = 4.0 * math.pi * (radii[i] ** 2) * float(exposed.mean())
        return out


def _atom_env_label(atom: Any) -> str:
    """Short medicinal-chemistry label for an RDKit heavy atom."""
    sym = atom.GetSymbol()
    hyb = str(atom.GetHybridization()).lower()
    in_ring = atom.IsInRing()
    arom = atom.GetIsAromatic()
    nh = atom.GetTotalNumHs()
    nbr_syms = [n.GetSymbol() for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]

    if sym == "C":
        if arom:
            return "aromatic CH" if nh > 0 else "aromatic C"
        if any(
            b.GetBondTypeAsDouble() == 2.0
            and b.GetOtherAtom(atom).GetSymbol() == "O"
            for b in atom.GetBonds()
        ):
            if "N" in nbr_syms:
                return "amide carbonyl C"
            if "O" in nbr_syms:
                return "ester/acid carbonyl C"
            return "carbonyl C"
        if nh == 3:
            return "terminal -CH3"
        if nh == 2:
            return "ring -CH2-" if in_ring else "aliphatic -CH2-"
        if nh == 1:
            return "ring CH" if in_ring else "aliphatic CH"
        return "quaternary C" if "sp3" in hyb else "sp2/sp C"
    if sym == "N":
        if arom:
            return "aromatic NH" if nh > 0 else "aromatic N"
        if atom.GetFormalCharge() > 0:
            return f"positively charged N(+{atom.GetFormalCharge()})"
        if nh == 2:
            return "primary amine/amide -NH2"
        if nh == 1:
            return "secondary amine/amide -NH-"
        return "tertiary N"
    if sym == "O":
        if atom.GetFormalCharge() < 0:
            return "anionic O-"
        if nh >= 1:
            return "hydroxyl -OH"
        if any(b.GetBondTypeAsDouble() == 2.0 for b in atom.GetBonds()):
            return "carbonyl/sulfonyl =O"
        return "ether/ester -O-"
    if sym in ("F", "Cl", "Br", "I"):
        return f"halogen -{sym}"
    if sym == "S":
        o_cnt = sum(1 for s in nbr_syms if s == "O")
        if o_cnt >= 2:
            return "sulfonyl/sulfonamide S"
        return "thioether/thiol S"
    return sym


def _prot_polar_role(resname: str, atom_name: str, element: str) -> str:
    """Classify a protein polar heavy atom as backbone/sidechain donor/acceptor."""
    rn = resname.upper()
    an = atom_name.upper()
    if an == "N":
        return "backbone_NH" if rn != "PRO" else "backbone_N"
    if an in ("O", "OXT"):
        return "backbone_CO"
    if (rn, an) in _POSITIVE_PROT_ATOMS:
        return "sidechain_donor_pos"
    if (rn, an) in _NEGATIVE_PROT_ATOMS:
        return "sidechain_acceptor_neg"
    if element == "N":
        return "sidechain_donor"
    if element == "O":
        if rn in ("SER", "THR", "TYR"):
            return "sidechain_donor_acceptor"
        return "sidechain_acceptor"
    if element == "S":
        return "sidechain_donor_acceptor" if rn == "CYS" else "sidechain_acceptor"
    return "sidechain_polar"


def _atoms_to_pdb_block(atoms: list[dict[str, Any]]) -> str:
    """Build a minimal PDB block from parsed atom dicts for RDKit MolFromPDBBlock."""
    lines: list[str] = []
    for idx, a in enumerate(atoms, 1):
        rec = "HETATM" if a.get("record", "HETATM") == "HETATM" else "ATOM  "
        an = str(a.get("atom_name") or a.get("element") or "C")[:4]
        rn = str(a.get("resname") or "LIG")[:3]
        ch = (str(a.get("chain") or "L"))[0]
        try:
            rseq = int(str(a.get("resseq") or 1))
        except ValueError:
            rseq = 1
        x, y, z = a["xyz"]
        el = str(a.get("element") or "C")[:2]
        lines.append(
            f"{rec:<6s}{idx:5d} {an:^4s} {rn:>3s} {ch:1s}{rseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {el:>2s}"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def _split_complex_atoms(
    atoms: list[dict[str, Any]], ligand_chain: str | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Partition heavy atoms into protein, ligand, waters, metals, and cofactors."""
    protein: list[dict[str, Any]] = []
    waters: list[dict[str, Any]] = []
    metals: list[dict[str, Any]] = []
    cofactors: list[dict[str, Any]] = []
    het_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for a in atoms:
        rn = str(a.get("resname") or "").upper()
        el = str(a.get("element") or "").upper()
        rec = a.get("record", "ATOM")
        if rn in _WATER_RESNAMES:
            waters.append(a)
        elif rec == "HETATM" and (el in _METAL_ELEMENTS or rn in _METAL_ELEMENTS):
            metals.append(a)
        elif rec == "HETATM":
            if rn in _COFACTOR_RESNAMES and (ligand_chain is None or a.get("chain") != ligand_chain):
                cofactors.append(a)
            else:
                key = (str(a.get("chain") or ""), str(a.get("resseq") or ""), rn)
                het_groups.setdefault(key, []).append(a)
        else:
            protein.append(a)

    ligand: list[dict[str, Any]] = []
    if ligand_chain:
        matching = [
            grp for (ch, _, _), grp in het_groups.items() if ch == ligand_chain
        ]
        if matching:
            ligand = max(matching, key=len)
        else:
            # Fallback if ligand was recorded as ATOM on ligand_chain
            chain_atoms = [a for a in protein if a.get("chain") == ligand_chain]
            if chain_atoms:
                ligand = chain_atoms
                protein = [a for a in protein if a.get("chain") != ligand_chain]
    elif het_groups:
        # Largest non-water, non-metal, non-cofactor HETATM residue
        best_key = max(het_groups, key=lambda k: len(het_groups[k]))
        ligand = het_groups[best_key]

    return {
        "protein": protein,
        "ligand": ligand,
        "waters": waters,
        "metals": metals,
        "cofactors": cofactors,
    }


def _reconstruct_ligand_mol(
    ligand_atoms: list[dict[str, Any]],
    template_smiles: str | None = None,
) -> Any:
    """Reconstruct an RDKit Mol with 3D coordinates from complex ligand atoms."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    if not ligand_atoms:
        return None
    block = _atoms_to_pdb_block(ligand_atoms)
    mol = None

    # When no template_smiles is supplied, PDB/mmCIF ATOM/HETATM blocks carry no
    # bond orders. Use OpenBabel's 3D bond-order perception first (preserving exact
    # heavy-atom order) so aromatic rings and carbonyls are not saturated to sp3.
    if not template_smiles:
        try:
            from openbabel import openbabel as ob

            conv = ob.OBConversion()
            conv.SetInAndOutFormats("pdb", "sdf")
            obmol = ob.OBMol()
            if conv.ReadString(obmol, block):
                sdf_block = conv.WriteString(obmol)
                m_ob = Chem.MolFromMolBlock(sdf_block, removeHs=True, sanitize=True)
                if m_ob is not None and m_ob.GetNumAtoms() == len(ligand_atoms):
                    mol = m_ob
        except Exception:
            mol = None

    if mol is None:
        mol = Chem.MolFromPDBBlock(block, sanitize=False, removeHs=False)
        if mol is None:
            return None
        if template_smiles:
            tmpl = Chem.MolFromSmiles(template_smiles)
            if tmpl is not None:
                try:
                    mol = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
                except Exception:
                    pass
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            try:
                Chem.SanitizeMol(
                    mol,
                    Chem.SanitizeFlags.SANITIZE_ALL
                    ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                    ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
                )
            except Exception:
                try:
                    mol.UpdatePropertyCache(strict=False)
                    Chem.FastFindRings(mol)
                except Exception:
                    pass
    return mol


def _check_internal_geometry(mol: Any) -> dict[str, Any]:
    """Inspect amide/ester planarity, out-of-plane substituents, clashes, and MMFF strain."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms

    out: dict[str, Any] = {
        "twisted_amides_esters": [],
        "cis_secondary_amides": [],
        "out_of_plane_substituents": [],
        "intraligand_clashes": [],
        "strain_kcal_mol": None,
    }
    if mol is None or mol.GetNumConformers() == 0:
        return out

    conf = mol.GetConformer()

    # 1. Twisted amides/esters and cis-secondary amides
    amide_pat = Chem.MolFromSmarts("[#6,#7,#8]-[#6](=[#8])-[#7X3]-[#6,#1]")
    ester_pat = Chem.MolFromSmarts("[#6]-[#6](=[#8])-[#8X2]-[#6]")
    seen_bonds: set[tuple[int, int]] = set()
    for kind, pat in (("amide", amide_pat), ("ester", ester_pat)):
        if pat is None:
            continue
        for match in mol.GetSubstructMatches(pat):
            # match: (r1, c_carb, o_carb, het, r2)
            r1, c_carb, _o_carb, het, r2 = match
            bkey = (min(c_carb, het), max(c_carb, het))
            if bkey in seen_bonds:
                continue
            seen_bonds.add(bkey)
            if mol.GetAtomWithIdx(c_carb).IsInRing() and mol.GetAtomWithIdx(het).IsInRing():
                continue  # lactam/lactone ring geometry is naturally cis
            try:
                omega = float(rdMolTransforms.GetDihedralDeg(conf, r1, c_carb, het, r2))
            except Exception:
                continue
            abs_omega = abs(omega)
            dev_from_planar = min(abs_omega, abs(180.0 - abs_omega))
            if dev_from_planar > 20.0:
                out["twisted_amides_esters"].append(
                    {
                        "kind": kind,
                        "atoms": [int(r1), int(c_carb), int(het), int(r2)],
                        "omega_deg": round(omega, 1),
                        "deviation_deg": round(dev_from_planar, 1),
                    }
                )
            if (
                kind == "amide"
                and mol.GetAtomWithIdx(het).GetTotalNumHs() >= 1
                and abs_omega < 45.0
            ):
                out["cis_secondary_amides"].append(
                    {
                        "atoms": [int(r1), int(c_carb), int(het), int(r2)],
                        "omega_deg": round(omega, 1),
                    }
                )

    # 2. Out-of-plane exocyclic substituents on aromatic rings (Fischer Fig. 1D)
    positions = conf.GetPositions()
    for atom in mol.GetAtoms():
        if not atom.GetIsAromatic():
            continue
        ring_nbrs = [
            n.GetIdx()
            for n in atom.GetNeighbors()
            if n.GetAtomicNum() > 1 and n.GetIsAromatic()
        ]
        if len(ring_nbrs) < 2:
            continue
        exo_nbrs = [
            n.GetIdx()
            for n in atom.GetNeighbors()
            if n.GetAtomicNum() > 1 and not n.IsInRing()
        ]
        if not exo_nbrs:
            continue
        p0 = positions[atom.GetIdx()]
        v1 = positions[ring_nbrs[0]] - p0
        v2 = positions[ring_nbrs[1]] - p0
        normal = np.cross(v1, v2)
        n_norm = float(np.linalg.norm(normal))
        if n_norm < 1e-6:
            continue
        normal = normal / n_norm
        for s_idx in exo_nbrs:
            vs = positions[s_idx] - p0
            s_norm = float(np.linalg.norm(vs))
            if s_norm < 1e-6:
                continue
            sin_angle = min(1.0, abs(float(np.dot(vs / s_norm, normal))))
            oop_deg = math.degrees(math.asin(sin_angle))
            if oop_deg > 15.0:
                out["out_of_plane_substituents"].append(
                    {
                        "ring_atom": int(atom.GetIdx()),
                        "substituent_atom": int(s_idx),
                        "element": mol.GetAtomWithIdx(s_idx).GetSymbol(),
                        "angle_deg": round(oop_deg, 1),
                    }
                )

    # 3. Intraligand steric clashes (non-bonded 1-5+ heavy pairs < 0.75 * sum(r_vdw))
    try:
        dist_mat = Chem.GetDistanceMatrix(mol)
    except Exception:
        dist_mat = None
    heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    if dist_mat is not None:
        for ii in range(len(heavy_idx)):
            i = heavy_idx[ii]
            ri = _VDW_RADII.get(mol.GetAtomWithIdx(i).GetSymbol().upper(), 1.70)
            for jj in range(ii + 1, len(heavy_idx)):
                j = heavy_idx[jj]
                if dist_mat[i, j] < 4:
                    continue
                rj = _VDW_RADII.get(mol.GetAtomWithIdx(j).GetSymbol().upper(), 1.70)
                d = float(np.linalg.norm(positions[i] - positions[j]))
                cutoff = 0.75 * (ri + rj)
                if d < cutoff:
                    out["intraligand_clashes"].append(
                        {
                            "atom_a": int(i),
                            "atom_b": int(j),
                            "distance_A": round(d, 2),
                            "cutoff_A": round(cutoff, 2),
                        }
                    )

    # 4. Internal strain (MMFF94s E_bound - E_local_min, fallback UFF)
    try:
        mol_h = Chem.AddHs(Chem.Mol(mol), addCoords=True)
        heavy_ids = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
        props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
        if props is not None:
            ff_bound = AllChem.MMFFGetMoleculeForceField(mol_h, props)
            if ff_bound is not None:
                for hid in heavy_ids:
                    ff_bound.AddFixedPoint(hid)
                ff_bound.Minimize(maxIts=100)
                e_bound = float(ff_bound.CalcEnergy())
                mol_free = Chem.Mol(mol_h)
                ff_free = AllChem.MMFFGetMoleculeForceField(mol_free, props)
                if ff_free is not None:
                    ff_free.Minimize(maxIts=500)
                    e_free = float(ff_free.CalcEnergy())
                    out["strain_kcal_mol"] = round(max(0.0, e_bound - e_free), 2)
        else:
            ff_bound = AllChem.UFFGetMoleculeForceField(mol_h)
            if ff_bound is not None:
                for hid in heavy_ids:
                    ff_bound.AddFixedPoint(hid)
                ff_bound.Minimize(maxIts=100)
                e_bound = float(ff_bound.CalcEnergy())
                mol_free = Chem.Mol(mol_h)
                ff_free = AllChem.UFFGetMoleculeForceField(mol_free)
                if ff_free is not None:
                    ff_free.Minimize(maxIts=500)
                    e_free = float(ff_free.CalcEnergy())
                    out["strain_kcal_mol"] = round(max(0.0, e_bound - e_free), 2)
    except Exception:
        pass

    return out


class ClientVisionMixin:
    """Fast 3D programmatic vision primitives grounded in Fischer et al. (2021)."""

    _get_data_type: Any
    _parse_structure_atoms: Any
    load_pdb: Any
    load_sdf: Any
    load_rdkit_mol: Any
    sa_score: Any

    def _resolve_point(self, target: Any, ligand_atoms: list[dict[str, Any]] | None = None) -> np.ndarray:
        """Resolve a 3D point from ``[x, y, z]``, an ``sdf_*`` ref, or ``'ligand'``."""
        if isinstance(target, str):
            if target.strip().lower() == "ligand":
                if not ligand_atoms:
                    raise AevomError("No ligand atoms found in structure to compute pocket center.")
                return np.asarray([a["xyz"] for a in ligand_atoms], dtype=np.float64).mean(axis=0)
            dt = self._get_data_type(target)
            if dt in ("sdf", "mol"):
                mol = self.load_rdkit_mol(target)
                if mol.GetNumConformers() == 0:
                    raise AevomError(f"'{target}' has no 3D conformer.")
                pos = mol.GetConformer().GetPositions()
                heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
                return np.asarray(pos[heavy if heavy else list(range(len(pos)))], dtype=np.float64).mean(axis=0)
            raise AevomError(f"Cannot resolve 3D point from reference '{target}' (type '{dt}').")
        arr = np.asarray(target, dtype=np.float64)
        if arr.shape != (3,):
            raise AevomError(f"Expected 3D coordinates [x, y, z], got shape {arr.shape}")
        return arr

    # ------------------------------------------------------------------ #
    # 1. inspect_pose (Fischer et al. 2021 programmatic pose inspection)
    # ------------------------------------------------------------------ #

    def inspect_pose(
        self,
        complex_ref: str,
        ligand_chain: str | None = None,
        ligand_sdf_ref: str | None = None,
        template_smiles: str | None = None,
        include_atom_map: bool = False,
    ) -> dict[str, Any]:
        """Quantitatively inspect a bound complex or posed SDF using Fischer et al. (2021) criteria.

        Returns SASA burial, solvent-exposed hydrophobes, unfilled subpockets,
        unsatisfied buried polar atoms (ligand and protein), backbone vs.
        sidechain H-bonds/salt bridges, hydrophilic-hydrophobic mismatch,
        electrostatic repulsion, metal/water proximity, twisted amides/esters,
        out-of-plane substituents, clashes, MMFF94s strain, and an atom map.
        """
        from rdkit import Chem
        from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

        dt = self._get_data_type(complex_ref)

        # Isolated SDF fallback (no receptor)
        if dt in ("sdf", "mol"):
            mol = self.load_rdkit_mol(complex_ref)
            mol_noh = Chem.RemoveHs(mol)
            smi = Chem.MolToSmiles(mol_noh)
            geom = _check_internal_geometry(mol_noh)
            conf = mol_noh.GetConformer() if mol_noh.GetNumConformers() else None
            atoms_out = []
            for a in mol_noh.GetAtoms():
                xyz = (
                    [round(float(v), 3) for v in conf.GetAtomPosition(a.GetIdx())]
                    if conf is not None
                    else None
                )
                atoms_out.append(
                    {
                        "index": int(a.GetIdx()),
                        "element": a.GetSymbol(),
                        "env_label": _atom_env_label(a),
                        "in_ring": bool(a.IsInRing()),
                        "aromatic": bool(a.GetIsAromatic()),
                        "num_hs": int(a.GetTotalNumHs()),
                        "coords": xyz,
                    }
                )
            flags: list[str] = []
            if geom["twisted_amides_esters"]:
                flags.append(f"{len(geom['twisted_amides_esters'])} twisted amide/ester bond(s)")
            if geom["cis_secondary_amides"]:
                flags.append(f"{len(geom['cis_secondary_amides'])} cis secondary amide(s)")
            if geom["out_of_plane_substituents"]:
                flags.append(f"{len(geom['out_of_plane_substituents'])} out-of-plane aromatic substituent(s)")
            if geom["intraligand_clashes"]:
                flags.append(f"{len(geom['intraligand_clashes'])} intraligand clash(es)")
            if geom["strain_kcal_mol"] is not None and geom["strain_kcal_mol"] > 10.0:
                flags.append(f"elevated internal strain ({geom['strain_kcal_mol']:.1f} kcal/mol)")
            return {
                "mode": "ligand_only",
                "reference": complex_ref,
                "smiles": smi,
                "formula": rdMolDescriptors.CalcMolFormula(mol_noh),
                "descriptors": {
                    "MW": round(float(Descriptors.MolWt(mol_noh)), 2),
                    "logP": round(float(Crippen.MolLogP(mol_noh)), 2),
                    "TPSA": round(float(Descriptors.TPSA(mol_noh)), 2),
                    "HBD": int(Lipinski.NumHDonors(mol_noh)),
                    "HBA": int(Lipinski.NumHAcceptors(mol_noh)),
                    "rotatable_bonds": int(Lipinski.NumRotatableBonds(mol_noh)),
                    "SA": round(float(self.sa_score(smi)), 2),
                },
                "functional_groups": describe_molecule(smi),
                "internal_geometry": geom,
                "ligand_atoms": atoms_out,
                "flags": flags,
            }

        all_atoms = self._parse_structure_atoms(complex_ref)
        parts = _split_complex_atoms(all_atoms, ligand_chain=ligand_chain)
        prot = parts["protein"]
        waters = parts["waters"]
        metals = parts["metals"]
        cofactors = parts["cofactors"]

        if ligand_sdf_ref:
            mol = Chem.RemoveHs(self.load_rdkit_mol(ligand_sdf_ref))
            if mol.GetNumConformers() == 0:
                raise AevomError(f"'{ligand_sdf_ref}' has no 3D conformer.")
            pos = mol.GetConformer().GetPositions()
            lig_atoms = [
                {
                    "record": "HETATM",
                    "atom_name": f"{a.GetSymbol()}{a.GetIdx()}",
                    "resname": "LIG",
                    "chain": ligand_chain or "L",
                    "resseq": "1",
                    "element": a.GetSymbol().upper(),
                    "xyz": (float(pos[a.GetIdx()][0]), float(pos[a.GetIdx()][1]), float(pos[a.GetIdx()][2])),
                }
                for a in mol.GetAtoms()
                if a.GetAtomicNum() > 1
            ]
        else:
            lig_atoms = parts["ligand"]
            mol = _reconstruct_ligand_mol(lig_atoms, template_smiles=template_smiles)
            if mol is not None:
                mol = Chem.RemoveHs(mol, sanitize=False)

        if not lig_atoms:
            raise AevomError(
                f"No ligand found in '{complex_ref}'. Pass ligand_chain=... or ligand_sdf_ref=..."
            )

        lig_xyz = np.asarray([a["xyz"] for a in lig_atoms], dtype=np.float64)
        lig_els = [str(a["element"]).upper() for a in lig_atoms]
        n_lig = len(lig_atoms)

        # Filter protein to 10 A shell around ligand for fast SASA & contacts
        prot_xyz_all = (
            np.asarray([a["xyz"] for a in prot], dtype=np.float64)
            if prot
            else np.zeros((0, 3), dtype=np.float64)
        )
        if len(prot_xyz_all):
            lo = lig_xyz.min(axis=0) - 10.0
            hi = lig_xyz.max(axis=0) + 10.0
            shell_mask = np.all((prot_xyz_all >= lo) & (prot_xyz_all <= hi), axis=1)
            shell_idx = np.nonzero(shell_mask)[0]
            shell_prot = [prot[i] for i in shell_idx]
            shell_xyz = prot_xyz_all[shell_idx]
        else:
            shell_prot = []
            shell_xyz = np.zeros((0, 3), dtype=np.float64)
        shell_els = [str(a["element"]).upper() for a in shell_prot]

        # 1. Shrake-Rupley SASA: ligand free vs. in complex, and protein pocket free vs. in complex
        lig_sasa_free = _compute_sasa_array(lig_xyz, lig_els)
        if len(shell_xyz):
            prot_sasa_free = _compute_sasa_array(shell_xyz, shell_els)
            comb_xyz = np.vstack([lig_xyz, shell_xyz])
            comb_els = lig_els + shell_els
            comb_sasa = _compute_sasa_array(comb_xyz, comb_els)
            lig_sasa_bound = comb_sasa[:n_lig]
            prot_sasa_bound = comb_sasa[n_lig:]
        else:
            prot_sasa_free = np.zeros(0, dtype=np.float64)
            lig_sasa_bound = lig_sasa_free.copy()
            prot_sasa_bound = np.zeros(0, dtype=np.float64)

        total_free = float(lig_sasa_free.sum())
        total_bound = float(lig_sasa_bound.sum())
        buried_total = max(0.0, total_free - total_bound)
        buried_pct = round(100.0 * buried_total / total_free, 1) if total_free > 1e-6 else 0.0

        is_lig_polar = np.array([el in ("N", "O") for el in lig_els], dtype=bool)
        buried_nonpolar = float(np.maximum(0.0, lig_sasa_free[~is_lig_polar] - lig_sasa_bound[~is_lig_polar]).sum())
        buried_polar = float(np.maximum(0.0, lig_sasa_free[is_lig_polar] - lig_sasa_bound[is_lig_polar]).sum())

        # Pairwise ligand-protein distances
        dist_lp = (
            np.sqrt(((lig_xyz[:, None, :] - shell_xyz[None, :, :]) ** 2).sum(axis=-1))
            if len(shell_xyz)
            else np.zeros((n_lig, 0), dtype=np.float64)
        )
        water_xyz = (
            np.asarray([w["xyz"] for w in waters], dtype=np.float64)
            if waters
            else np.zeros((0, 3), dtype=np.float64)
        )
        metal_xyz = (
            np.asarray([m["xyz"] for m in metals], dtype=np.float64)
            if metals
            else np.zeros((0, 3), dtype=np.float64)
        )

        # Determine ligand formal charges & donor/acceptor roles via RDKit when available
        lig_charge = [0] * n_lig
        lig_env = [""] * n_lig
        lig_is_hbd = [False] * n_lig
        lig_is_hba = [False] * n_lig
        if mol is not None and mol.GetNumAtoms() == n_lig:
            for idx, a in enumerate(mol.GetAtoms()):
                lig_charge[idx] = int(a.GetFormalCharge())
                lig_env[idx] = _atom_env_label(a)
                el = a.GetSymbol().upper()
                if el in ("N", "O"):
                    lig_is_hbd[idx] = a.GetTotalNumHs() > 0
                    lig_is_hba[idx] = not (el == "N" and a.GetFormalCharge() > 0)
        else:
            for idx, el in enumerate(lig_els):
                lig_env[idx] = el
                if el in ("N", "O"):
                    lig_is_hbd[idx] = True
                    lig_is_hba[idx] = True

        # 2. H-bonds / salt bridges (backbone vs sidechain, buried vs exposed)
        polar_interactions: list[dict[str, Any]] = []
        satisfied_lig_polar: set[int] = set()
        satisfied_prot_polar: set[int] = set()
        protein_clashes: list[dict[str, Any]] = []
        electrostatic_repulsions: list[dict[str, Any]] = []
        hydrophilic_hydrophobic_mismatches: list[dict[str, Any]] = []

        # Also check water/metal partners for ligand polar satisfaction
        if len(water_xyz):
            d_lw = np.sqrt(((lig_xyz[:, None, :] - water_xyz[None, :, :]) ** 2).sum(axis=-1))
            for i in range(n_lig):
                if is_lig_polar[i] and float(d_lw[i].min()) <= 3.5:
                    satisfied_lig_polar.add(i)
        if len(metal_xyz):
            d_lm = np.sqrt(((lig_xyz[:, None, :] - metal_xyz[None, :, :]) ** 2).sum(axis=-1))
            for i in range(n_lig):
                if lig_els[i] in ("N", "O", "S") and float(d_lm[i].min()) <= 2.8:
                    satisfied_lig_polar.add(i)

        if len(shell_xyz):
            # Protein-ligand clashes (< 2.2 A)
            clash_pairs = np.argwhere(dist_lp < 2.2)
            for li, pi in clash_pairs:
                pa = shell_prot[int(pi)]
                protein_clashes.append(
                    {
                        "ligand_atom_idx": int(li),
                        "ligand_element": lig_els[int(li)],
                        "residue": f"{pa['resname']}{pa['resseq']}",
                        "chain": pa["chain"],
                        "protein_atom": pa["atom_name"],
                        "distance_A": round(float(dist_lp[li, pi]), 2),
                    }
                )
            protein_clashes.sort(key=lambda c: c["distance_A"])

            # Polar contacts, salt bridges, electrostatic repulsion, and mismatch
            for li in range(n_lig):
                el = lig_els[li]
                # Contacts within 4.5 A
                near_p = np.nonzero(dist_lp[li] <= 4.5)[0]
                if len(near_p) == 0:
                    continue

                if is_lig_polar[li]:
                    within_4 = [int(pi) for pi in near_p if dist_lp[li, pi] <= 4.0]
                    if len(within_4) >= 3 and all(
                        shell_els[pi] in ("C", "S") for pi in within_4
                    ):
                        hydrophilic_hydrophobic_mismatches.append(
                            {
                                "ligand_atom_idx": int(li),
                                "element": el,
                                "env_label": lig_env[li],
                                "formal_charge": lig_charge[li],
                                "exposed_sasa_A2": round(float(lig_sasa_bound[li]), 1),
                                "surrounding_apolar_atoms": len(within_4),
                                "nearest_residues": sorted(
                                    {f"{shell_prot[pi]['resname']}{shell_prot[pi]['resseq']}" for pi in within_4}
                                )[:5],
                            }
                        )

                for pi in near_p:
                    pi = int(pi)
                    pa = shell_prot[pi]
                    pel = shell_els[pi]
                    d = float(dist_lp[li, pi])
                    rn_an = (pa["resname"].upper(), pa["atom_name"].upper())

                    # Electrostatic repulsion (like-charge < 4.5 A)
                    if (lig_charge[li] > 0 and rn_an in _POSITIVE_PROT_ATOMS) or (
                        lig_charge[li] < 0 and rn_an in _NEGATIVE_PROT_ATOMS
                    ):
                        electrostatic_repulsions.append(
                            {
                                "ligand_atom_idx": int(li),
                                "ligand_charge": lig_charge[li],
                                "residue": f"{pa['resname']}{pa['resseq']}",
                                "chain": pa["chain"],
                                "protein_atom": pa["atom_name"],
                                "distance_A": round(d, 2),
                            }
                        )

                    if not (is_lig_polar[li] and pel in ("N", "O")):
                        continue

                    is_salt = d <= 4.0 and (
                        (lig_charge[li] > 0 and rn_an in _NEGATIVE_PROT_ATOMS)
                        or (lig_charge[li] < 0 and rn_an in _POSITIVE_PROT_ATOMS)
                    )
                    if d <= 3.5 or is_salt:
                        satisfied_lig_polar.add(li)
                        satisfied_prot_polar.add(pi)
                        is_bb = pa["atom_name"].upper() in _BACKBONE_POLAR
                        l_sasa = float(lig_sasa_bound[li])
                        p_sasa = float(prot_sasa_bound[pi])
                        if l_sasa < 5.0 and p_sasa < 10.0:
                            env = "buried"
                        elif l_sasa > 15.0 or p_sasa > 20.0:
                            env = "solvent_exposed"
                        else:
                            env = "partially_buried"
                        polar_interactions.append(
                            {
                                "type": "salt_bridge" if is_salt else "hbond",
                                "ligand_atom_idx": int(li),
                                "ligand_element": el,
                                "residue": f"{pa['resname']}{pa['resseq']}",
                                "chain": pa["chain"],
                                "protein_atom": pa["atom_name"],
                                "backbone_or_sidechain": "backbone" if is_bb else "sidechain",
                                "environment": env,
                                "distance_A": round(d, 2),
                            }
                        )

        # 3. Unsatisfied buried polar atoms (ligand AND protein)
        # Check intramolecular H-bond satisfaction on ligand (>= 4 bonds apart, <= 3.2 A)
        if mol is not None and mol.GetNumAtoms() == n_lig:
            try:
                from rdkit import Chem

                tdist = Chem.GetDistanceMatrix(mol)
                for i in range(n_lig):
                    if not is_lig_polar[i] or i in satisfied_lig_polar:
                        continue
                    for j in range(n_lig):
                        if i == j or not is_lig_polar[j] or tdist[i, j] < 4:
                            continue
                        if float(np.linalg.norm(lig_xyz[i] - lig_xyz[j])) <= 3.2:
                            satisfied_lig_polar.add(i)
                            break
            except Exception:
                pass

        unsatisfied_ligand_polar: list[dict[str, Any]] = []
        for li in range(n_lig):
            if (
                is_lig_polar[li]
                and (lig_is_hbd[li] or lig_is_hba[li])
                and float(lig_sasa_bound[li]) < 5.0
                and li not in satisfied_lig_polar
            ):
                nearest_res = None
                if len(shell_xyz):
                    ni = int(np.argmin(dist_lp[li]))
                    pa = shell_prot[ni]
                    nearest_res = f"{pa['resname']}{pa['resseq']}({pa['chain']}):{pa['atom_name']} ({dist_lp[li, ni]:.1f} A)"
                unsatisfied_ligand_polar.append(
                    {
                        "ligand_atom_idx": int(li),
                        "element": lig_els[li],
                        "env_label": lig_env[li],
                        "exposed_sasa_A2": round(float(lig_sasa_bound[li]), 1),
                        "nearest_protein_atom": nearest_res,
                    }
                )

        # Protein polar atoms newly buried by ligand (> 5 A^2 delta SASA) without H-bond partner
        unsatisfied_protein_polar: list[dict[str, Any]] = []
        if len(shell_xyz):
            # Precompute intra-protein + water H-bond satisfaction for pocket polar atoms
            prot_polar_idx = [
                pi for pi, el in enumerate(shell_els) if el in ("N", "O")
            ]
            for pi in prot_polar_idx:
                if pi in satisfied_prot_polar:
                    continue
                delta_sasa = float(prot_sasa_free[pi] - prot_sasa_bound[pi])
                if delta_sasa < 5.0 or float(prot_sasa_bound[pi]) >= 5.0:
                    continue
                if float(dist_lp[:, pi].min()) > 5.0:
                    continue
                # Check if satisfied by another protein polar atom (different residue) or water
                pa = shell_prot[pi]
                other_polar = [
                    pj for pj in prot_polar_idx
                    if pj != pi
                    and (shell_prot[pj]["chain"], shell_prot[pj]["resseq"]) != (pa["chain"], pa["resseq"])
                    and float(np.linalg.norm(shell_xyz[pi] - shell_xyz[pj])) <= 3.3
                ]
                has_water = len(water_xyz) > 0 and float(
                    np.linalg.norm(water_xyz - shell_xyz[pi], axis=1).min()
                ) <= 3.5
                if not other_polar and not has_water:
                    unsatisfied_protein_polar.append(
                        {
                            "residue": f"{pa['resname']}{pa['resseq']}",
                            "chain": pa["chain"],
                            "atom": pa["atom_name"],
                            "role": _prot_polar_role(pa["resname"], pa["atom_name"], shell_els[pi]),
                            "delta_sasa_A2": round(delta_sasa, 1),
                            "remaining_sasa_A2": round(float(prot_sasa_bound[pi]), 1),
                        }
                    )

        # 4. Solvent-exposed hydrophobic ligand atoms
        solvent_exposed_hydrophobes: list[dict[str, Any]] = []
        for li in range(n_lig):
            if lig_els[li] in _APOLAR_ELEMENTS and float(lig_sasa_bound[li]) > 15.0:
                solvent_exposed_hydrophobes.append(
                    {
                        "ligand_atom_idx": int(li),
                        "element": lig_els[li],
                        "env_label": lig_env[li],
                        "exposed_sasa_A2": round(float(lig_sasa_bound[li]), 1),
                    }
                )

        # 5. Unfilled subpockets adjacent to the bound ligand
        unfilled_subpockets: list[dict[str, Any]] = []
        if len(shell_xyz):
            g_lo = lig_xyz.min(axis=0) - 5.5
            g_hi = lig_xyz.max(axis=0) + 5.5
            xs = np.arange(g_lo[0], g_hi[0] + 0.1, 1.5)
            ys = np.arange(g_lo[1], g_hi[1] + 0.1, 1.5)
            zs = np.arange(g_lo[2], g_hi[2] + 0.1, 1.5)
            if len(xs) * len(ys) * len(zs) <= 30000:
                gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
                grid = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
                d_gl = np.sqrt(((grid[:, None, :] - lig_xyz[None, :, :]) ** 2).sum(axis=-1)).min(axis=1)
                shell_pts = grid[(d_gl >= 3.0) & (d_gl <= 6.0)]
                if len(shell_pts):
                    d_gp = np.sqrt(((shell_pts[:, None, :] - shell_xyz[None, :, :]) ** 2).sum(axis=-1))
                    min_gp = d_gp.min(axis=1)
                    enc = (d_gp <= 6.0).sum(axis=1)
                    # Open cavity (protein clearance >= 2.4 A) yet enclosed (>= 12 protein atoms within 6 A)
                    cav_mask = (min_gp >= 2.4) & (enc >= 12)
                    cav_pts = shell_pts[cav_mask]
                    cav_enc = enc[cav_mask]
                    if len(cav_pts):
                        order = np.argsort(-cav_enc)
                        used = np.zeros(len(cav_pts), dtype=bool)
                        for idx in order:
                            if used[idx]:
                                continue
                            c_dists = np.linalg.norm(cav_pts - cav_pts[idx], axis=1)
                            cluster = np.nonzero((~used) & (c_dists <= 3.0))[0]
                            used[cluster] = True
                            if len(cluster) < 2:
                                continue
                            centroid = cav_pts[cluster].mean(axis=0)
                            near_l_idx = int(np.argmin(np.linalg.norm(lig_xyz - centroid, axis=1)))
                            near_p_idx = np.argsort(np.linalg.norm(shell_xyz - centroid, axis=1))[:6]
                            near_res = []
                            for pi in near_p_idx:
                                label = f"{shell_prot[int(pi)]['resname']}{shell_prot[int(pi)]['resseq']}"
                                if label not in near_res:
                                    near_res.append(label)
                            unfilled_subpockets.append(
                                {
                                    "centroid": [round(float(v), 2) for v in centroid],
                                    "grid_points": len(cluster),
                                    "nearest_ligand_atom_idx": near_l_idx,
                                    "distance_to_ligand_A": round(
                                        float(np.linalg.norm(lig_xyz[near_l_idx] - centroid)), 2
                                    ),
                                    "lining_residues": near_res[:4],
                                }
                            )
                            if len(unfilled_subpockets) >= 3:
                                break

        # 6. Metals, cofactors, and waters within 4.5 A
        nearby_metals = []
        for m in metals:
            d = float(np.linalg.norm(lig_xyz - np.asarray(m["xyz"]), axis=1).min())
            if d <= 4.5:
                nearby_metals.append(
                    {
                        "element": m["element"],
                        "resname": m["resname"],
                        "chain": m["chain"],
                        "resseq": m["resseq"],
                        "min_distance_A": round(d, 2),
                    }
                )
        nearby_waters = []
        for w in waters:
            d = float(np.linalg.norm(lig_xyz - np.asarray(w["xyz"]), axis=1).min())
            if d <= 4.0:
                nearby_waters.append(
                    {
                        "chain": w["chain"],
                        "resseq": w["resseq"],
                        "coords": [round(float(v), 2) for v in w["xyz"]],
                        "min_distance_A": round(d, 2),
                    }
                )
        nearby_cofactors = []
        if cofactors:
            cf_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
            for c in cofactors:
                cf_groups.setdefault((c["chain"], c["resseq"], c["resname"]), []).append(c)
            for (ch, rs, rn), grp in cf_groups.items():
                c_xyz = np.asarray([a["xyz"] for a in grp], dtype=np.float64)
                d = float(np.sqrt(((lig_xyz[:, None, :] - c_xyz[None, :, :]) ** 2).sum(axis=-1)).min())
                if d <= 4.5:
                    nearby_cofactors.append(
                        {"resname": rn, "chain": ch, "resseq": rs, "min_distance_A": round(d, 2)}
                    )

        # 7. Internal ligand geometry & strain
        geom = _check_internal_geometry(mol)
        smi = None
        descriptors = None
        func_groups = None
        if mol is not None:
            try:
                smi = Chem.MolToSmiles(mol)
                descriptors = {
                    "MW": round(float(Descriptors.MolWt(mol)), 2),
                    "logP": round(float(Crippen.MolLogP(mol)), 2),
                    "TPSA": round(float(Descriptors.TPSA(mol)), 2),
                    "HBD": int(Lipinski.NumHDonors(mol)),
                    "HBA": int(Lipinski.NumHAcceptors(mol)),
                    "rotatable_bonds": int(Lipinski.NumRotatableBonds(mol)),
                    "SA": round(float(self.sa_score(smi)), 2),
                }
                func_groups = describe_molecule(smi)
            except Exception:
                pass

        # Atom-indexed table
        ligand_atom_map = []
        for li in range(n_lig):
            nearest_prot = None
            if len(shell_xyz):
                ni = int(np.argmin(dist_lp[li]))
                pa = shell_prot[ni]
                nearest_prot = f"{pa['resname']}{pa['resseq']}({pa['chain']}):{pa['atom_name']} ({dist_lp[li, ni]:.1f} A)"
            ligand_atom_map.append(
                {
                    "index": int(li),
                    "element": lig_els[li],
                    "env_label": lig_env[li],
                    "exposed_sasa_A2": round(float(lig_sasa_bound[li]), 1),
                    "buried": bool(lig_sasa_bound[li] < 5.0),
                    "nearest_protein": nearest_prot,
                    "coords": [round(float(v), 2) for v in lig_xyz[li]],
                }
            )

        # Concise medicinal-chemistry flags headline
        flags: list[str] = []
        if unsatisfied_ligand_polar:
            flags.append(
                f"{len(unsatisfied_ligand_polar)} unsatisfied buried ligand polar atom(s) "
                f"(indices {[x['ligand_atom_idx'] for x in unsatisfied_ligand_polar]})"
            )
        if unsatisfied_protein_polar:
            flags.append(
                f"{len(unsatisfied_protein_polar)} newly buried unsatisfied protein polar atom(s) "
                f"({', '.join(x['residue'] + ':' + x['atom'] for x in unsatisfied_protein_polar[:4])})"
            )
        if solvent_exposed_hydrophobes:
            flags.append(
                f"{len(solvent_exposed_hydrophobes)} solvent-exposed hydrophobic ligand atom(s) (>15 A^2)"
            )
        if hydrophilic_hydrophobic_mismatches:
            flags.append(
                f"{len(hydrophilic_hydrophobic_mismatches)} hydrophilic-hydrophobic mismatch(es)"
            )
        if electrostatic_repulsions:
            flags.append(f"{len(electrostatic_repulsions)} like-charge electrostatic repulsion(s)")
        if protein_clashes:
            flags.append(
                f"{len(protein_clashes)} protein-ligand steric clash(es) (closest {protein_clashes[0]['distance_A']} A at {protein_clashes[0]['residue']}:{protein_clashes[0]['protein_atom']})"
            )
        if geom["twisted_amides_esters"]:
            flags.append(f"{len(geom['twisted_amides_esters'])} twisted amide/ester bond(s)")
        if geom["cis_secondary_amides"]:
            flags.append(f"{len(geom['cis_secondary_amides'])} cis secondary amide(s)")
        if geom["out_of_plane_substituents"]:
            flags.append(f"{len(geom['out_of_plane_substituents'])} out-of-plane aromatic substituent(s)")
        if geom["strain_kcal_mol"] is not None and geom["strain_kcal_mol"] > 10.0:
            flags.append(f"elevated internal ligand strain ({geom['strain_kcal_mol']:.1f} kcal/mol)")
        if nearby_metals:
            flags.append(
                f"metal ion(s) within 4.5 A ({', '.join(m['element'] + '@' + str(m['min_distance_A']) + 'A' for m in nearby_metals)}) -- verify coordination & protonation state"
            )

        bb_hbonds = sum(1 for x in polar_interactions if x["backbone_or_sidechain"] == "backbone")
        buried_hbonds = sum(1 for x in polar_interactions if x["environment"] == "buried")

        result_dict: dict[str, Any] = {
            "flags": flags,
            "mode": "complex",
            "reference": complex_ref,
            "smiles": smi,
            "complementarity": {
                "buried_sasa_pct": buried_pct,
                "ligand_free_sasa_A2": round(total_free, 1),
                "ligand_complex_sasa_A2": round(total_bound, 1),
                "buried_nonpolar_sasa_A2": round(buried_nonpolar, 1),
                "buried_polar_sasa_A2": round(buried_polar, 1),
                "solvent_exposed_hydrophobes": solvent_exposed_hydrophobes,
                "unfilled_subpockets": unfilled_subpockets,
            },
            "polar_summary": {
                "total": len(polar_interactions),
                "backbone": bb_hbonds,
                "sidechain": len(polar_interactions) - bb_hbonds,
                "buried": buried_hbonds,
            },
            "unsatisfied_buried_polar": {
                "ligand": unsatisfied_ligand_polar,
                "protein": unsatisfied_protein_polar,
            },
            "mismatches_and_repulsions": {
                "hydrophilic_hydrophobic_mismatches": hydrophilic_hydrophobic_mismatches,
                "electrostatic_repulsions": electrostatic_repulsions,
            },
            "protein_clashes": protein_clashes[:10],
            "internal_geometry": geom,
            "polar_interactions": polar_interactions[:15],
            "cofactors_and_solvent": {
                "metals": nearby_metals,
                "cofactors": nearby_cofactors,
                "waters": nearby_waters[:10],
            },
            "descriptors": descriptors,
            "functional_groups": func_groups,
        }
        if include_atom_map:
            result_dict["ligand_atoms"] = ligand_atom_map
        else:
            result_dict["num_ligand_heavy_atoms"] = len(ligand_atom_map)
        return result_dict

    # ------------------------------------------------------------------ #
    # 2. pocket_profile
    # ------------------------------------------------------------------ #

    def pocket_profile(
        self,
        structure_ref: str,
        center_or_ligand_ref: Any = "ligand",
        radius: float = 6.0,
        ligand_chain: str | None = None,
    ) -> dict[str, Any]:
        """Map pocket lining residues, buried/backbone polar anchors, cofactors, and open rays."""
        all_atoms = self._parse_structure_atoms(structure_ref)
        parts = _split_complex_atoms(all_atoms, ligand_chain=ligand_chain)
        prot = parts["protein"]
        if not prot:
            raise AevomError(f"No protein ATOM records found in '{structure_ref}'.")

        center = self._resolve_point(center_or_ligand_ref, ligand_atoms=parts["ligand"])
        prot_xyz = np.asarray([a["xyz"] for a in prot], dtype=np.float64)
        prot_els = [str(a["element"]).upper() for a in prot]
        dists = np.linalg.norm(prot_xyz - center, axis=1)

        # Compute SASA on a local 12 A shell around center so burial tags are fast & exact
        shell_idx = np.nonzero(dists <= max(radius + 6.0, 12.0))[0]
        shell_sasa_map: dict[int, float] = {}
        if len(shell_idx):
            shell_sasa = _compute_sasa_array(
                prot_xyz[shell_idx], [prot_els[int(i)] for i in shell_idx]
            )
            for pos, orig_i in enumerate(shell_idx):
                shell_sasa_map[int(orig_i)] = float(shell_sasa[pos])

        pocket_idx = np.nonzero(dists <= radius)[0]
        res_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        polar_anchors: list[dict[str, Any]] = []
        hydrophobic_coords: dict[tuple[str, str, str], list[np.ndarray]] = {}

        for i in pocket_idx:
            i = int(i)
            a = prot[i]
            d = float(dists[i])
            key = (a["chain"], a["resseq"], a["resname"].upper())
            rec = res_map.get(key)
            if rec is None or d < rec["min_distance_A"]:
                res_map[key] = {
                    "chain": a["chain"],
                    "resnum": a["resseq"],
                    "resname": a["resname"].upper(),
                    "min_distance_A": round(d, 2),
                    "nearest_atom": a["atom_name"],
                    "category": _RESIDUE_CATEGORY.get(a["resname"].upper(), "other"),
                }
            el = prot_els[i]
            sasa = shell_sasa_map.get(i, 0.0)
            if el in _POLAR_ELEMENTS and sasa > 0.5:
                role = _prot_polar_role(a["resname"], a["atom_name"], el)
                polar_anchors.append(
                    {
                        "residue": f"{a['resname'].upper()}{a['resseq']}",
                        "chain": a["chain"],
                        "atom": a["atom_name"],
                        "element": el,
                        "role": role,
                        "backbone_or_sidechain": (
                            "backbone" if a["atom_name"].upper() in _BACKBONE_POLAR else "sidechain"
                        ),
                        "exposed_sasa_A2": round(sasa, 1),
                        "buried_pocket": bool(sasa < 15.0),
                        "distance_to_center_A": round(d, 2),
                        "coords": [round(float(v), 2) for v in prot_xyz[i]],
                    }
                )
            elif el == "C" and _RESIDUE_CATEGORY.get(a["resname"].upper()) in ("hydrophobic", "aromatic"):
                hydrophobic_coords.setdefault(key, []).append(prot_xyz[i])

        lining = sorted(res_map.values(), key=lambda r: r["min_distance_A"])
        polar_anchors.sort(key=lambda p: (p["backbone_or_sidechain"] != "backbone", p["distance_to_center_A"]))

        hydrophobic_patches = [
            {
                "residue": f"{rn}{rs}",
                "chain": ch,
                "apolar_atoms_in_pocket": len(pts),
                "centroid": [round(float(v), 2) for v in np.mean(pts, axis=0)],
            }
            for (ch, rs, rn), pts in sorted(
                hydrophobic_coords.items(), key=lambda item: -len(item[1])
            )[:12]
        ]

        metals_in = [
            {
                "element": m["element"],
                "resname": m["resname"],
                "chain": m["chain"],
                "resseq": m["resseq"],
                "distance_to_center_A": round(float(np.linalg.norm(np.asarray(m["xyz"]) - center)), 2),
                "coords": [round(float(v), 2) for v in m["xyz"]],
            }
            for m in parts["metals"]
            if float(np.linalg.norm(np.asarray(m["xyz"]) - center)) <= radius + 2.0
        ]
        waters_in = [
            {
                "chain": w["chain"],
                "resseq": w["resseq"],
                "distance_to_center_A": round(float(np.linalg.norm(np.asarray(w["xyz"]) - center)), 2),
                "coords": [round(float(v), 2) for v in w["xyz"]],
            }
            for w in parts["waters"]
            if float(np.linalg.norm(np.asarray(w["xyz"]) - center)) <= radius
        ]

        # Open-space radial directions via Fibonacci sphere ray casting
        local_xyz = prot_xyz[shell_idx] if len(shell_idx) else prot_xyz
        rays = _fibonacci_sphere(36)
        ray_scores = []
        for u in rays:
            depth = 0.0
            for step in np.arange(1.5, 12.1, 0.5):
                pt = center + u * step
                if len(local_xyz) and float(np.linalg.norm(local_xyz - pt, axis=1).min()) < 2.4:
                    break
                depth = float(step)
            if depth < 2.5:
                continue
            probe_pt = center + u * min(4.0, depth)
            burial_atoms = int((np.linalg.norm(local_xyz - probe_pt, axis=1) <= 8.0).sum())
            ray_scores.append((depth * min(burial_atoms / 50.0, 1.0), depth, burial_atoms, u))
        ray_scores.sort(key=lambda r: -r[0])

        open_directions = []
        for _, depth, burial_atoms, u in ray_scores:
            if any(float(np.dot(u, prev["unit_vector"])) > 0.7 for prev in open_directions):
                continue
            open_directions.append(
                {
                    "unit_vector": [round(float(v), 3) for v in u],
                    "open_depth_A": round(depth, 1),
                    "burial_atoms_8A": burial_atoms,
                    "solvent_facing": bool(burial_atoms < 25),
                }
            )
            if len(open_directions) >= 3:
                break

        return {
            "structure_ref": structure_ref,
            "center": [round(float(v), 2) for v in center],
            "radius": float(radius),
            "num_lining_residues": len(lining),
            "lining_residues": lining[:15],
            "polar_anchors": polar_anchors[:12],
            "hydrophobic_patches": hydrophobic_patches[:8],
            "metals_and_cofactors": metals_in,
            "pocket_waters": sorted(waters_in, key=lambda w: w["distance_to_center_A"])[:8],
            "open_directions": open_directions,
        }

    # ------------------------------------------------------------------ #
    # 3. corridor_residues
    # ------------------------------------------------------------------ #

    def corridor_residues(
        self,
        structure_ref: str,
        point_a: Any,
        point_b: Any,
        radius: float = 4.5,
        margin: float = 1.5,
    ) -> dict[str, Any]:
        """Inspect protein atoms lining the cylindrical corridor between two 3D points."""
        all_atoms = self._parse_structure_atoms(structure_ref)
        prot = _split_complex_atoms(all_atoms)["protein"]
        if not prot:
            raise AevomError(f"No protein ATOM records found in '{structure_ref}'.")

        pt_a = self._resolve_point(point_a)
        pt_b = self._resolve_point(point_b)
        vec = pt_b - pt_a
        span = float(np.linalg.norm(vec))
        if span < 1e-6:
            raise AevomError("point_a and point_b must be distinct 3D points.")
        axis = vec / span

        prot_xyz = np.asarray([a["xyz"] for a in prot], dtype=np.float64)
        rel = prot_xyz - pt_a
        proj = rel @ axis
        t_lo = min(margin, span * 0.25)
        t_hi = max(span - margin, span * 0.75)
        in_span = (proj >= t_lo) & (proj <= t_hi)
        perp_vec = rel - proj[:, None] * axis[None, :]
        perp_dist = np.linalg.norm(perp_vec, axis=1)

        hits = np.nonzero(in_span & (perp_dist <= radius))[0]
        min_clearance = float(perp_dist[in_span].min()) if np.any(in_span) else None

        steric_walls: list[dict[str, Any]] = []
        polar_opportunities: list[dict[str, Any]] = []
        hydrophobic_lining: list[dict[str, Any]] = []

        for idx in hits[np.argsort(perp_dist[hits])]:
            idx = int(idx)
            a = prot[idx]
            d = float(perp_dist[idx])
            t_frac = float(proj[idx] / span)
            el = str(a["element"]).upper()
            entry = {
                "residue": f"{a['resname'].upper()}{a['resseq']}",
                "chain": a["chain"],
                "atom": a["atom_name"],
                "element": el,
                "clearance_A": round(d, 2),
                "axial_fraction": round(t_frac, 2),
                "coords": [round(float(v), 2) for v in prot_xyz[idx]],
            }
            if d < 2.8:
                steric_walls.append(entry)
            elif el in _POLAR_ELEMENTS:
                entry["backbone_or_sidechain"] = (
                    "backbone" if a["atom_name"].upper() in _BACKBONE_POLAR else "sidechain"
                )
                entry["role"] = _prot_polar_role(a["resname"], a["atom_name"], el)
                polar_opportunities.append(entry)
            else:
                hydrophobic_lining.append(entry)

        return {
            "structure_ref": structure_ref,
            "point_a": [round(float(v), 2) for v in pt_a],
            "point_b": [round(float(v), 2) for v in pt_b],
            "span_angstrom": round(span, 2),
            "min_clearance_angstrom": None if min_clearance is None else round(min_clearance, 2),
            "steric_walls": steric_walls[:12],
            "polar_opportunities": polar_opportunities[:12],
            "hydrophobic_lining": hydrophobic_lining[:12],
        }

    # ------------------------------------------------------------------ #
    # 4. pose_drift
    # ------------------------------------------------------------------ #

    def pose_drift(
        self,
        complex_ref: str | list[str],
        reference_refs: str | list[str] | None = None,
        pocket_ref: str | None = None,
        ligand_chain: str | None = None,
        mode: str = "auto",
        pocket_residues: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Measure CA-aligned fragment/MCS pose drift of predicted complex(es) vs references.

        Supports single or multi-sample ``complex_ref`` (PDB or mmCIF) against
        posed fragment ``sdf_*`` refs or reference PDB/mmCIF complexes. When
        ``reference_refs`` is omitted and ``complex_ref`` is a list of >=2
        poses, compares all poses against ``complex_ref[0]`` for ensemble spread.
        Pass ``pocket_residues`` (e.g. ``[("A", 18), ("A", 26)]`` or ``["A:18", ...]``)
        to restrict Kabsch CA alignment to exact pocket residues.
        """
        from rdkit import Chem
        from rdkit.Chem import rdFMCS

        complex_list = [complex_ref] if isinstance(complex_ref, str) else list(complex_ref)
        if reference_refs is None:
            if len(complex_list) >= 2:
                ref_list = [complex_list[0]]
            else:
                raise AevomError(
                    "pose_drift requires reference_refs (e.g. other Boltz-2 samples "
                    "or posed fragment SDF refs), or pass a list of >=2 complex_refs "
                    "to measure ensemble consensus spread."
                )
        else:
            ref_list = [reference_refs] if isinstance(reference_refs, str) else list(reference_refs)
        if not complex_list or not ref_list:
            raise AevomError("pose_drift requires at least one complex_ref and one reference_ref.")

        pocket_res_set: set[tuple[str, str]] | None = None
        if pocket_residues:
            parsed_res: set[tuple[str, str]] = set()
            for item in pocket_residues:
                if isinstance(item, str) and ":" in item:
                    ch, rs = item.split(":", 1)
                    parsed_res.add((ch.strip(), rs.strip()))
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    parsed_res.add((str(item[0]).strip(), str(item[1]).strip()))
            if parsed_res:
                pocket_res_set = parsed_res

        # Reference pocket CA map for Kabsch alignment
        ref_ca: dict[tuple[str, str], np.ndarray] = {}
        ca_source = pocket_ref
        if ca_source is None:
            for r in ref_list:
                if self._get_data_type(r) in ("pdb", "mmcif", "cif", "annotated_cif"):
                    ca_source = r
                    break
        if ca_source is not None:
            for a in self._parse_structure_atoms(ca_source):
                if a.get("record") == "ATOM" and a.get("atom_name") == "CA":
                    ref_ca[(a["chain"], a["resseq"])] = np.asarray(a["xyz"], dtype=np.float64)

        # Load reference ligand/fragment RDKit mols + 3D heavy coords
        ref_mols: list[tuple[str, Any, np.ndarray]] = []
        for r in ref_list:
            rdt = self._get_data_type(r)
            if rdt in ("sdf", "mol"):
                rmol = Chem.RemoveHs(self.load_rdkit_mol(r))
                if rmol.GetNumConformers() == 0:
                    raise AevomError(f"Reference '{r}' carries no 3D coordinates.")
                rcoords = np.asarray(rmol.GetConformer().GetPositions(), dtype=np.float64)
            elif rdt in ("pdb", "mmcif", "cif", "annotated_cif"):
                rparts = _split_complex_atoms(self._parse_structure_atoms(r))
                if not rparts["ligand"]:
                    raise AevomError(f"No ligand found in reference complex '{r}'.")
                rmol = _reconstruct_ligand_mol(rparts["ligand"])
                if rmol is None:
                    raise AevomError(f"Could not reconstruct ligand from '{r}'.")
                rmol = Chem.RemoveHs(rmol, sanitize=False)
                rcoords = np.asarray([a["xyz"] for a in rparts["ligand"]], dtype=np.float64)
            else:
                raise AevomError(f"Unsupported reference type '{rdt}' for '{r}'.")
            ref_mols.append((r, rmol, rcoords))

        per_complex: list[dict[str, Any]] = []
        all_aligned_ligs: list[np.ndarray] = []

        for cref in complex_list:
            catoms = self._parse_structure_atoms(cref)
            cparts = _split_complex_atoms(catoms, ligand_chain=ligand_chain)
            if not cparts["ligand"]:
                per_complex.append({"complex_ref": cref, "error": "no ligand found"})
                continue

            rot = np.eye(3, dtype=np.float64)
            trans = np.zeros(3, dtype=np.float64)
            ca_rmsd: float | None = None
            if ref_ca:
                c_ca = {
                    (a["chain"], a["resseq"]): np.asarray(a["xyz"], dtype=np.float64)
                    for a in cparts["protein"]
                    if a.get("atom_name") == "CA"
                }
                shared = [k for k in ref_ca if k in c_ca]
                if pocket_res_set:
                    pocket_shared = [k for k in shared if k in pocket_res_set]
                    if len(pocket_shared) >= 3:
                        shared = pocket_shared
                if len(shared) >= 3:
                    mob = np.asarray([c_ca[k] for k in shared], dtype=np.float64)
                    tgt = np.asarray([ref_ca[k] for k in shared], dtype=np.float64)
                    rot, trans = _kabsch_align(mob, tgt)
                    diff = (mob @ rot + trans) - tgt
                    ca_rmsd = round(float(np.sqrt((diff * diff).sum(axis=1).mean())), 3)

            lig_mol = _reconstruct_ligand_mol(cparts["ligand"])
            if lig_mol is not None:
                lig_mol = Chem.RemoveHs(lig_mol, sanitize=False)
            lig_xyz = np.asarray([a["xyz"] for a in cparts["ligand"]], dtype=np.float64) @ rot + trans
            all_aligned_ligs.append(lig_xyz)

            ref_results: list[dict[str, Any]] = []
            for r_id, rmol, rcoords in ref_mols:
                best_rmsd: float | None = None
                best_max_disp: float | None = None
                best_centroid_shift: float | None = None
                match_mode = "none"
                matched_atoms = 0

                if lig_mol is not None and len(lig_xyz) == lig_mol.GetNumAtoms():
                    # Try substructure match first (symmetry-aware min RMSD)
                    if mode in ("auto", "substructure"):
                        matches = lig_mol.GetSubstructMatches(rmol, uniquify=False)
                        if not matches:
                            # Bond-order-agnostic fallback (PDB/mmCIF ligands may lack aromatic perception)
                            q_any = Chem.Mol(rmol)
                            for b in q_any.GetBonds():
                                b.SetBondType(Chem.BondType.UNSPECIFIED)
                                b.SetIsAromatic(False)
                            matches = lig_mol.GetSubstructMatches(q_any, uniquify=False)
                        for m_idx in matches[:256]:
                            cand_pts = lig_xyz[list(m_idx)]
                            diffs = cand_pts - rcoords
                            d_per_atom = np.sqrt((diffs * diffs).sum(axis=1))
                            rmsd = float(np.sqrt((d_per_atom * d_per_atom).mean()))
                            if best_rmsd is None or rmsd < best_rmsd:
                                best_rmsd = rmsd
                                best_max_disp = float(d_per_atom.max())
                                best_centroid_shift = float(
                                    np.linalg.norm(cand_pts.mean(axis=0) - rcoords.mean(axis=0))
                                )
                                match_mode = "substructure"
                                matched_atoms = len(m_idx)

                    # MCS fallback for modified analogs / scaffold hops
                    if best_rmsd is None and mode in ("auto", "mcs"):
                        mcs = rdFMCS.FindMCS(
                            [rmol, lig_mol],
                            bondCompare=rdFMCS.BondCompare.CompareAny,
                            ringMatchesRingOnly=False,
                            timeout=3,
                        )
                        if mcs.numAtoms >= 3 and mcs.smartsString:
                            patt = Chem.MolFromSmarts(mcs.smartsString)
                            if patt is not None:
                                r_matches = rmol.GetSubstructMatches(patt, uniquify=False)[:32]
                                l_matches = lig_mol.GetSubstructMatches(patt, uniquify=False)[:64]
                                for rm in r_matches:
                                    r_pts = rcoords[list(rm)]
                                    for lm in l_matches:
                                        l_pts = lig_xyz[list(lm)]
                                        diffs = l_pts - r_pts
                                        d_per_atom = np.sqrt((diffs * diffs).sum(axis=1))
                                        rmsd = float(np.sqrt((d_per_atom * d_per_atom).mean()))
                                        if best_rmsd is None or rmsd < best_rmsd:
                                            best_rmsd = rmsd
                                            best_max_disp = float(d_per_atom.max())
                                            best_centroid_shift = float(
                                                np.linalg.norm(l_pts.mean(axis=0) - r_pts.mean(axis=0))
                                            )
                                            match_mode = "mcs"
                                            matched_atoms = len(rm)

                ref_results.append(
                    {
                        "reference": r_id,
                        "matched": best_rmsd is not None,
                        "match_mode": match_mode,
                        "matched_atoms": matched_atoms,
                        "rmsd_angstrom": None if best_rmsd is None else round(best_rmsd, 3),
                        "centroid_shift_angstrom": (
                            None if best_centroid_shift is None else round(best_centroid_shift, 3)
                        ),
                        "max_atom_displacement_angstrom": (
                            None if best_max_disp is None else round(best_max_disp, 3)
                        ),
                        "within_2A": bool(best_rmsd is not None and best_rmsd < 2.0),
                    }
                )

            rmsds_found = [r["rmsd_angstrom"] for r in ref_results if r["rmsd_angstrom"] is not None]
            per_complex.append(
                {
                    "complex_ref": cref,
                    "protein_ca_rmsd": ca_rmsd,
                    "references": ref_results,
                    "overall_max_rmsd": max(rmsds_found) if rmsds_found else None,
                    "all_within_2A": bool(ref_results and all(r["within_2A"] for r in ref_results)),
                }
            )

        # Multi-pose consensus spread across aligned ligand conformations
        consensus: dict[str, Any] = {}
        if len(all_aligned_ligs) > 1:
            base = all_aligned_ligs[0]
            spreads = []
            for other in all_aligned_ligs[1:]:
                if len(other) == len(base):
                    diff = other - base
                    spreads.append(float(np.sqrt((diff * diff).sum(axis=1).mean())))
            if spreads:
                consensus = {
                    "num_poses": len(all_aligned_ligs),
                    "consensus_rmsd_median": round(float(np.median(spreads)), 3),
                    "consensus_rmsd_max": round(float(np.max(spreads)), 3),
                }

        if len(per_complex) == 1:
            return per_complex[0]
        return {"poses": per_complex, "consensus": consensus}
