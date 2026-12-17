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

"""System preparation: PDBFixer, then solvent, then an OpenMM System.

Explicit solvent uses Modeller.addSolvent for the box, water and ions; implicit
solvent builds a GB system directly. Either way the result says which atoms are
the solute, which the trajectory, the restraints and the viewer use.
"""

from __future__ import annotations

import io
from collections import Counter
from dataclasses import dataclass, field
from math import sqrt
from typing import Any, Optional

import numpy as np
import openmm
from openmm import Vec3, unit
from openmm.app import (
    PME,
    AllBonds,
    CutoffNonPeriodic,
    ForceField,
    HAngles,
    HBonds,
    LJPME,
    Modeller,
    NoCutoff,
    Topology,
)
from pdbfixer import PDBFixer
from pdbfixer.pdbfixer import dnaResidues, proteinResidues, rnaResidues

from .defaults import MDParameters

_IMPLICIT_XML = {"GBn2": "implicit/gbn2.xml", "OBC2": "implicit/obc2.xml"}
_CONSTRAINTS = {"HBonds": HBonds, "AllBonds": AllBonds, "HAngles": HAngles}
_NONBONDED = {"PME": PME, "LJPME": LJPME}
_PROTEIN = set(proteinResidues)
_KEPT_BY_PDBFIXER = _PROTEIN | set(dnaResidues) | set(rnaResidues)
WATER_RESIDUES = {"HOH", "WAT", "H2O", "TIP3", "SOL"}
# Monovalent ions Modeller.addSolvent adds, by residue name; kept in an already-solvated input.
SOLVENT_IONS = {"NA": "Na+", "CL": "Cl-", "K": "K+", "LI": "Li+", "RB": "Rb+", "CS": "Cs+", "F": "F-", "BR": "Br-",
                "IOD": "I-"}
METALS = {"ZN", "CA", "MG", "FE", "FE2", "MN", "CU", "CU1", "CO", "NI", "CD", "HG", "SR", "BA", "PT", "AU", "AG"}
BACKBONE_ATOMS = {"N", "CA", "C", "O"}
# Fewer waters per residue than this means crystal waters, not a solvent box.
SOLVATED_WATERS_PER_RESIDUE = 3
# Global parameters of the restraint forces, one per restraint kind.
RESTRAINT_PARAMETER = {"heavy_solute": "restraint_heavy_k", "backbone": "restraint_backbone_k"}


class PrepError(ValueError):
    """The structure cannot be prepared; the message says why."""


@dataclass
class PreparedSystem:
    topology: Topology
    positions: unit.Quantity
    system: openmm.System
    atoms: int
    warnings: list[dict[str, str]] = field(default_factory=list)
    solute_indices: list[int] = field(default_factory=list)
    solute_topology: Optional[Topology] = None
    restraint_atoms: dict[str, list[int]] = field(default_factory=dict)
    barostat_index: Optional[int] = None
    forcefield: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    ligands: list[Any] = field(default_factory=list)  # app.ligands.Ligand, atom indices in this topology
    residue_map: dict[int, tuple[str, str, str]] = field(default_factory=dict)

    @property
    def periodic(self) -> bool:
        return self.system.usesPeriodicBoundaryConditions()


_RESMAP_PREFIX = "REMARK 400 AEVOM_RESMAP "


def extract_solute_residue_map(topology: Topology) -> dict[int, tuple[str, str, str]]:
    """Map solute residue index -> original (chain_id, auth_seq_id, ins_code)."""
    mapping: dict[int, tuple[str, str, str]] = {}
    for residue in topology.residues():
        if residue.name in WATER_RESIDUES or residue.name in SOLVENT_IONS:
            continue
        chain_id = (residue.chain.id or "").strip() or "A"
        ins = (getattr(residue, "insertionCode", "") or "").strip()
        mapping[residue.index] = (chain_id, str(residue.id).strip(), ins)
    return mapping


def format_residue_map_remarks(residue_map: dict[int, tuple[str, str, str]]) -> str:
    """Serialize solute residue numbering into standard PDB REMARK 400 lines."""
    if not residue_map:
        return ""
    tokens = [
        f"{idx}={chain}:{res_id}:{ins}"
        for idx, (chain, res_id, ins) in sorted(residue_map.items())
    ]
    lines: list[str] = []
    current = _RESMAP_PREFIX
    for token in tokens:
        sep = "" if current == _RESMAP_PREFIX else " "
        if len(current) + len(sep) + len(token) > 78 and current != _RESMAP_PREFIX:
            lines.append(current)
            current = _RESMAP_PREFIX + token
        else:
            current += sep + token
    if current != _RESMAP_PREFIX:
        lines.append(current)
    return "\n".join(lines)


def parse_residue_map_remarks(pdb_text: str) -> dict[int, tuple[str, str, str]]:
    """Recover original solute (chain, auth_seq_id, ins_code) from REMARK 400 lines."""
    mapping: dict[int, tuple[str, str, str]] = {}
    for line in pdb_text.splitlines():
        if not line.startswith(_RESMAP_PREFIX):
            continue
        body = line[len(_RESMAP_PREFIX):].strip()
        for token in body.split():
            idx_s, sep, rest = token.partition("=")
            if not sep:
                continue
            parts = rest.split(":")
            if len(parts) != 3:
                continue
            try:
                idx = int(idx_s)
            except ValueError:
                continue
            mapping[idx] = (parts[0] or "A", parts[1], parts[2])
    return mapping


def debye_kappa(salt_molar: float, solvent_dielectric: float, temperature_k: float) -> unit.Quantity:
    """Salt screening for ForceField-built GB, which takes kappa, not a concentration.

    Same expression OpenMM's AmberPrmtopFile uses for implicitSolventSaltConc.
    """
    per_angstrom = 50.33355 * (salt_molar / solvent_dielectric / temperature_k) ** 0.5
    return per_angstrom / unit.angstrom


def box_vectors(edge_nm: float, shape: str) -> tuple[Vec3, Vec3, Vec3]:
    """Box vectors whose periodic images are ``edge_nm`` apart; the shapes Modeller.addSolvent builds."""
    if shape == "cube":
        vectors = (Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1))
    elif shape == "dodecahedron":
        vectors = (Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0.5, 0.5, 0.5 * sqrt(2)))
    elif shape == "octahedron":
        vectors = (Vec3(1, 0, 0), Vec3(1 / 3, 2 * sqrt(2) / 3, 0), Vec3(-1 / 3, sqrt(2) / 3, sqrt(6) / 3))
    else:
        raise ValueError(f"unknown box shape {shape!r}")
    return tuple(v * edge_nm for v in vectors) * unit.nanometer


def _residue_counts(topology: Topology) -> Counter:
    return Counter(residue.name for residue in topology.residues())


def is_solvated(topology: Topology) -> bool:
    """A periodic box and bulk water, not just crystal waters."""
    if topology.getPeriodicBoxVectors() is None:
        return False
    counts = _residue_counts(topology)
    waters = sum(counts[name] for name in WATER_RESIDUES)
    others = sum(n for name, n in counts.items() if name not in WATER_RESIDUES and name not in SOLVENT_IONS)
    return waters >= SOLVATED_WATERS_PER_RESIDUE * max(1, others)


def _set_model(fixer: PDBFixer, modeller: Modeller) -> None:
    fixer.topology, fixer.positions = modeller.topology, modeller.positions


# Structural divalent metals supported by OpenMM AMBER ion XMLs (with coordination restraints)
SUPPORTED_STRUCTURAL_METALS = {"MG", "ZN", "CA", "MN", "FE", "FE2"}


def _strip_pdb_hydrogens(pdb_text: str) -> str:
    """Remove hydrogen ATOM/HETATM records so reduce/PROPKA/Modeller start cleanly."""
    out: list[str] = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            elem = line[76:78].strip().upper() if len(line) >= 78 else ""
            aname = line[12:16].strip().upper()
            if elem in ("H", "D") or (not elem and (aname.startswith("H") or (len(aname) > 1 and aname[0].isdigit() and aname[1] == "H"))):
                continue
        out.append(line)
    return "\n".join(out) + "\n"


def _run_reduce_flips(structure_pdb: str) -> tuple[str, list[dict[str, str]]]:
    """Run AmberTools ``reduce -FLIP -Quiet`` to optimize Asn/Gln/His sidechain flips,
    then strip reduce's added hydrogens so OpenMM/PROPKA3 can assign protonation cleanly."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    reduce_bin = shutil.which("reduce")
    if not reduce_bin:
        return structure_pdb, [
            {"code": "reduce_unavailable", "message": "AmberTools reduce not found; skipped Asn/Gln/His flip check."}
        ]
    with tempfile.TemporaryDirectory(prefix="aevom_reduce_") as tmp:
        inp = Path(tmp) / "in.pdb"
        inp.write_text(_strip_pdb_hydrogens(structure_pdb))
        try:
            proc = subprocess.run(
                [reduce_bin, "-FLIP", "-Quiet", str(inp)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            # reduce returns 0 or 1 even on valid flipped PDB output
            if proc.stdout and ("ATOM" in proc.stdout or "HETATM" in proc.stdout):
                return _strip_pdb_hydrogens(proc.stdout), []
        except Exception as exc:
            return structure_pdb, [
                {"code": "reduce_failed", "message": f"reduce -FLIP failed ({exc}); using input coordinates."}
            ]
    return structure_pdb, []


def _disulfide_cys_indices(topology: Topology, positions) -> set[int]:
    """Return residue indices of disulfide-bonded CYS residues (SG-SG <= 2.5 A)."""
    pos_a = positions.value_in_unit(unit.angstrom)
    sg_atoms = [
        a for a in topology.atoms()
        if a.residue.name.upper() in ("CYS", "CYX") and a.name.strip() == "SG"
    ]
    bonded: set[int] = set()
    for i in range(len(sg_atoms)):
        p1 = pos_a[sg_atoms[i].index]
        for j in range(i + 1, len(sg_atoms)):
            p2 = pos_a[sg_atoms[j].index]
            d2 = (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2
            if d2 <= 2.5 * 2.5:
                bonded.add(sg_atoms[i].residue.index)
                bonded.add(sg_atoms[j].residue.index)
    return bonded


def _compute_propka_variants(
    structure_pdb: str, topology: Topology, positions, ph: float
) -> tuple[list[Optional[str]], list[dict[str, Any]], list[dict[str, str]]]:
    """Compute structure-aware residue protonation states with PROPKA3.

    Returns ``(variants_list, assignments, warnings)`` suitable for OpenMM
    ``Modeller.addHydrogens(forcefield, pH=ph, variants=variants_list)``.
    """
    try:
        import propka.run as propka_run
    except ImportError:
        return (
            [None] * topology.getNumResidues(),
            [],
            [{"code": "propka_unavailable", "message": "PROPKA3 not installed; using PDBFixer pH defaults."}],
        )

    import tempfile
    from pathlib import Path

    pka_map: dict[tuple[str, str, str, str], float] = {}
    with tempfile.TemporaryDirectory(prefix="aevom_propka_") as tmp:
        pdb_path = Path(tmp) / "prot.pdb"
        pdb_path.write_text(structure_pdb)
        try:
            mol = propka_run.single(str(pdb_path), optargs=["--quiet"], write_pka=False)
            conf = mol.conformations.get("AVR") or next(iter(mol.conformations.values()))
            for grp in conf.groups:
                ins = (getattr(grp.atom, "icode", "") or "").strip()
                res_num_val = getattr(grp.atom, "res_num", getattr(grp.atom, "res_numb", ""))
                key = (
                    (grp.atom.chain_id or "").strip(),
                    str(res_num_val).strip(),
                    ins,
                    grp.residue_type.strip().upper(),
                )
                pka_map[key] = float(grp.pka_value)
        except Exception as exc:
            return (
                [None] * topology.getNumResidues(),
                [],
                [{"code": "propka_failed", "message": f"PROPKA3 failed ({exc}); falling back to PDBFixer pH defaults."}],
            )

    disulfides = _disulfide_cys_indices(topology, positions)
    variants: list[Optional[str]] = []
    assignments: list[dict[str, Any]] = []
    for res in topology.residues():
        rname = res.name.upper()
        ins = (getattr(res, "insertionCode", "") or "").strip()
        key = ((res.chain.id or "").strip(), str(res.id).strip(), ins, rname)
        pka = pka_map.get(key)
        chosen: Optional[str] = None
        if pka is not None:
            if rname == "ASP" and pka > ph:
                chosen = "ASH"
            elif rname == "GLU" and pka > ph:
                chosen = "GLH"
            elif rname == "HIS":
                chosen = "HIP" if pka > ph else None
            elif rname == "LYS" and pka < ph:
                chosen = "LYN"
            elif rname == "CYS" and pka < ph and res.index not in disulfides:
                chosen = "CYM"
        variants.append(chosen)
        if chosen is not None:
            assignments.append(
                {
                    "chain": res.chain.id,
                    "res_id": str(res.id),
                    "resname": rname,
                    "assigned": chosen,
                    "pka": round(pka, 2) if pka is not None else None,
                    "ph": ph,
                }
            )
    return variants, assignments, []


def _detect_chain_breaks(topology: Topology, positions) -> list[dict[str, Any]]:
    """Detect internal peptide backbone breaks (C(i)-N(i+1) > 2.5 A)."""
    breaks: list[dict[str, Any]] = []
    pos_a = positions.value_in_unit(unit.angstrom)
    for chain in topology.chains():
        prot_res = [r for r in chain.residues() if r.name in _PROTEIN]
        for prev_r, next_r in zip(prot_res, prot_res[1:]):
            c_atom = next((a for a in prev_r.atoms() if a.name == "C"), None)
            n_atom = next((a for a in next_r.atoms() if a.name == "N"), None)
            if c_atom is None or n_atom is None:
                continue
            p1, p2 = pos_a[c_atom.index], pos_a[n_atom.index]
            dist = sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2)
            if dist > 2.5:
                breaks.append(
                    {
                        "chain": chain.id,
                        "after": f"{prev_r.name}{prev_r.id}",
                        "before": f"{next_r.name}{next_r.id}",
                        "gap_angstrom": round(dist, 2),
                        "prev_res_index": prev_r.index,
                        "next_res_index": next_r.index,
                    }
                )
    return breaks


def _unit_vec(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        fn = float(np.linalg.norm(fallback))
        return fallback / fn if fn > 1e-6 else np.array([1.0, 0.0, 0.0])
    return v / n


def _ortho_in_plane(axis: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Unit vector orthogonal to ``axis`` lying in the (axis, ref) plane."""
    proj = ref - float(np.dot(ref, axis)) * axis
    if float(np.linalg.norm(proj)) < 1e-6:
        alt = np.array([0.0, 1.0, 0.0]) if abs(axis[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        proj = alt - float(np.dot(alt, axis)) * axis
    return proj / float(np.linalg.norm(proj))


def _cap_chain_breaks(
    fixer: PDBFixer,
    breaks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Insert NME (C-terminal) and ACE (N-terminal) caps at internal chain breaks and split chains.

    Splitting the topology into separate polymer chains at each break allows OpenMM's AMBER
    force-field templates to parametrize neutral NME/ACE caps cleanly without creating
    artificial internal zwitterionic (-COO- / -NH3+) charges at missing-loop gaps.
    """
    from openmm.app import Element

    if not breaks:
        return [], []

    c_elem = Element.getBySymbol("C")
    n_elem = Element.getBySymbol("N")
    o_elem = Element.getBySymbol("O")
    h_elem = Element.getBySymbol("H")

    def _methyl_hydrogens(center: np.ndarray, parent: np.ndarray, ref_plane: np.ndarray) -> list[np.ndarray]:
        """Place 3 tetrahedral methyl H atoms (1.09 A, 109.5 deg) around ``center`` away from ``parent``."""
        axis = _unit_vec(center - parent, np.array([1.0, 0.0, 0.0]))
        e1 = _ortho_in_plane(axis, ref_plane)
        e2 = np.cross(axis, e1)
        # cos(70.53 deg) = 1/3 along axis, sin(70.53 deg) = sqrt(8)/3 perpendicular
        r_ch = 1.09
        c_ax = 1.0 / 3.0
        s_ax = sqrt(8.0) / 3.0
        pts: list[np.ndarray] = []
        for k in range(3):
            ang = 2.0 * np.pi * k / 3.0
            d = c_ax * axis + s_ax * (np.cos(ang) * e1 + np.sin(ang) * e2)
            pts.append(center + r_ch * d)
        return pts

    pos_a = np.array([[p.x, p.y, p.z] for p in fixer.positions.value_in_unit(unit.angstrom)], dtype=float)
    prev_break_map = {b["prev_res_index"]: b for b in breaks if "prev_res_index" in b}
    next_break_map = {b["next_res_index"]: b for b in breaks if "next_res_index" in b}
    broken_atom_pairs: set[frozenset[int]] = set()
    for res in fixer.topology.residues():
        if res.index in prev_break_map:
            b = prev_break_map[res.index]
            c_a = next((a for a in res.atoms() if a.name == "C"), None)
            next_res = next((r for r in fixer.topology.residues() if r.index == b["next_res_index"]), None)
            n_a = next((a for a in next_res.atoms() if a.name == "N"), None) if next_res is not None else None
            if c_a is not None and n_a is not None:
                broken_atom_pairs.add(frozenset({c_a.index, n_a.index}))

    new_top = Topology()
    if fixer.topology.getPeriodicBoxVectors() is not None:
        new_top.setPeriodicBoxVectors(fixer.topology.getPeriodicBoxVectors())
    new_positions_a: list[np.ndarray] = []
    atom_map: dict[int, Any] = {}
    extra_bonds: list[tuple[Any, Any]] = []
    capped: list[dict[str, Any]] = []

    cos121 = -0.515038
    sin121 = 0.857167
    cos116 = -0.438371
    sin116 = 0.898794

    for chain in fixer.topology.chains():
        cur_chain = new_top.addChain(chain.id)
        for res in chain.residues():
            res_atoms = list(res.atoms())
            if res.index in next_break_map:
                # Insert N-terminal ACE cap before next_r on the newly split chain
                n_orig = next((a for a in res_atoms if a.name == "N"), None)
                ca_orig = next((a for a in res_atoms if a.name == "CA"), None)
                c_orig = next((a for a in res_atoms if a.name == "C"), None)
                if n_orig is not None:
                    p_n = pos_a[n_orig.index]
                    p_ca = pos_a[ca_orig.index] if ca_orig is not None else p_n + np.array([1.46, 0.0, 0.0])
                    p_c = pos_a[c_orig.index] if c_orig is not None else p_ca + np.array([0.0, 1.52, 0.0])
                    v_nca = _unit_vec(p_ca - p_n, np.array([1.0, 0.0, 0.0]))
                    perp = _ortho_in_plane(v_nca, p_c - p_ca)
                    # Place ACE:C at 1.33 A from N at ~121 deg from N->CA
                    u_nc = _unit_vec(cos121 * v_nca + sin121 * perp, -v_nca)
                    p_ace_c = p_n + 1.33 * u_nc
                    # Place ACE:CH3 and ACE:O in the peptide plane opposite/trans to N->CA
                    u_cn = -u_nc
                    plane = _ortho_in_plane(u_cn, v_nca)
                    p_ace_ch3 = p_ace_c + 1.52 * (cos116 * u_cn - sin116 * plane)
                    p_ace_o = p_ace_c + 1.23 * (cos121 * u_cn + sin121 * plane)

                    ace_id = f"{res.id}A" if str(res.id).isdigit() else "ACE"
                    try:
                        ace_num = max(0, int(str(res.id)) - 1)
                        ace_id = str(ace_num)
                    except ValueError:
                        pass
                    ace_res = new_top.addResidue("ACE", cur_chain, id=ace_id)
                    a_ch3 = new_top.addAtom("CH3", c_elem, ace_res)
                    a_c = new_top.addAtom("C", c_elem, ace_res)
                    a_o = new_top.addAtom("O", o_elem, ace_res)
                    a_hh31 = new_top.addAtom("HH31", h_elem, ace_res)
                    a_hh32 = new_top.addAtom("HH32", h_elem, ace_res)
                    a_hh33 = new_top.addAtom("HH33", h_elem, ace_res)
                    ace_hs = _methyl_hydrogens(p_ace_ch3, p_ace_c, plane)
                    new_positions_a.extend([p_ace_ch3, p_ace_c, p_ace_o, *ace_hs])
                    extra_bonds.extend([
                        (a_ch3, a_c),
                        (a_c, a_o),
                        (a_ch3, a_hh31),
                        (a_ch3, a_hh32),
                        (a_ch3, a_hh33),
                    ])
                    pending_ace_c = a_c
                else:
                    pending_ace_c = None
            else:
                pending_ace_c = None

            new_res = new_top.addResidue(res.name, cur_chain, id=res.id, insertionCode=res.insertionCode)
            is_c_break = res.index in prev_break_map
            for a in res_atoms:
                if is_c_break and a.name == "OXT":
                    continue
                na = new_top.addAtom(a.name, a.element, new_res)
                atom_map[a.index] = na
                new_positions_a.append(pos_a[a.index])
                if pending_ace_c is not None and a.name == "N":
                    extra_bonds.append((pending_ace_c, na))

            if is_c_break:
                # Append C-terminal NME cap after prev_r, then split chain
                c_orig = next((a for a in res_atoms if a.name == "C"), None)
                ca_orig = next((a for a in res_atoms if a.name == "CA"), None)
                o_orig = next((a for a in res_atoms if a.name == "O"), None)
                if c_orig is not None and c_orig.index in atom_map:
                    p_c = pos_a[c_orig.index]
                    p_ca = pos_a[ca_orig.index] if ca_orig is not None else p_c - np.array([1.52, 0.0, 0.0])
                    p_o = pos_a[o_orig.index] if o_orig is not None else p_c + np.array([0.0, 1.23, 0.0])
                    v_cca = _unit_vec(p_ca - p_c, np.array([-1.0, 0.0, 0.0]))
                    v_co = _unit_vec(p_o - p_c, np.array([0.0, 1.0, 0.0]))
                    u_cn = _unit_vec(-(v_cca + v_co), -v_cca)
                    p_nme_n = p_c + 1.33 * u_cn
                    plane = _ortho_in_plane(u_cn, v_cca)
                    p_nme_ch3 = p_nme_n + 1.46 * (-cos121 * u_cn + sin121 * plane)

                    nme_id = "NME"
                    try:
                        nme_id = str(int(str(res.id)) + 1)
                    except ValueError:
                        pass
                    nme_res = new_top.addResidue("NME", cur_chain, id=nme_id)
                    n_nme = new_top.addAtom("N", n_elem, nme_res)
                    h_nme = new_top.addAtom("H", h_elem, nme_res)
                    ch3_nme = new_top.addAtom("CH3", c_elem, nme_res)
                    hh31_nme = new_top.addAtom("HH31", h_elem, nme_res)
                    hh32_nme = new_top.addAtom("HH32", h_elem, nme_res)
                    hh33_nme = new_top.addAtom("HH33", h_elem, nme_res)
                    # Amide N-H sits trans to N-CH3 in the peptide plane (1.01 A)
                    p_nme_h = p_nme_n + 1.01 * _unit_vec(-cos121 * u_cn - sin121 * plane, -plane)
                    nme_hs = _methyl_hydrogens(p_nme_ch3, p_nme_n, plane)
                    new_positions_a.extend([p_nme_n, p_nme_h, p_nme_ch3, *nme_hs])
                    extra_bonds.extend([
                        (atom_map[c_orig.index], n_nme),
                        (n_nme, h_nme),
                        (n_nme, ch3_nme),
                        (ch3_nme, hh31_nme),
                        (ch3_nme, hh32_nme),
                        (ch3_nme, hh33_nme),
                    ])
                    capped.append(
                        {
                            "chain": chain.id,
                            "c_cap": f"NME after {prev_break_map[res.index]['after']}",
                            "n_cap": f"ACE before {prev_break_map[res.index]['before']}",
                            "gap_angstrom": prev_break_map[res.index]["gap_angstrom"],
                        }
                    )
                cur_chain = new_top.addChain(chain.id)

    for a1, a2 in fixer.topology.bonds():
        if frozenset({a1.index, a2.index}) in broken_atom_pairs:
            continue
        if a1.index in atom_map and a2.index in atom_map:
            new_top.addBond(atom_map[a1.index], atom_map[a2.index])
    for b1, b2 in extra_bonds:
        new_top.addBond(b1, b2)

    fixer.topology = new_top
    fixer.positions = [Vec3(float(p[0]), float(p[1]), float(p[2])) for p in new_positions_a] * unit.angstrom
    return capped, []


def _add_metal_coordination_restraints(
    system: openmm.System, topology: Topology, positions, k_kj_mol_nm2: float = 20000.0
) -> int:
    """Add gentle harmonic coordination restraints between retained structural metals and N/O/S donors <= 2.6 A."""
    pos_nm = positions.value_in_unit(unit.nanometer)
    metals = [
        a for a in topology.atoms() if a.residue.name.upper() in SUPPORTED_STRUCTURAL_METALS
    ]
    if not metals:
        return 0
    donors = [
        a
        for a in topology.atoms()
        if a.residue.name not in WATER_RESIDUES
        and a.residue.name.upper() not in SUPPORTED_STRUCTURAL_METALS
        and a.element is not None
        and a.element.symbol in ("N", "O", "S")
    ]
    if not donors:
        return 0
    bond_force = openmm.HarmonicBondForce()
    bond_force.setName("metal_coordination_restraints")
    if system.usesPeriodicBoundaryConditions():
        bond_force.setUsesPeriodicBoundaryConditions(True)
    count = 0
    for m in metals:
        mp = pos_nm[m.index]
        for d in donors:
            dp = pos_nm[d.index]
            r = sqrt((mp[0] - dp[0]) ** 2 + (mp[1] - dp[1]) ** 2 + (mp[2] - dp[2]) ** 2)
            if 0.14 <= r <= 0.26:
                bond_force.addBond(m.index, d.index, r * unit.nanometer, k_kj_mol_nm2 * unit.kilojoules_per_mole / unit.nanometer**2)
                count += 1
    if count > 0:
        system.addForce(bond_force)
    return count


def fix(structure_pdb: str, params: MDParameters, ligand_resnames: frozenset[str] = frozenset(),
        ligand_coords_nm: Optional[list[tuple[float, float, float]]] = None,
        ) -> tuple[PDBFixer, bool, list[dict[str, str]], dict[str, Any]]:
    """PDBFixer (+ optional reduce flips, PROPKA3, structural metals, pocket waters, chain break diagnostics)."""
    warnings: list[dict[str, str]] = []
    prep_meta: dict[str, Any] = {
        "protonation_method": params.prep.protonation_method,
        "protonation_assignments": [],
        "chain_breaks": [],
        "kept_metals": [],
        "kept_pocket_waters": 0,
    }

    input_pdb = structure_pdb
    if params.prep.flip_sidechains:
        input_pdb, red_warn = _run_reduce_flips(input_pdb)
        warnings.extend(red_warn)

    try:
        fixer = PDBFixer(pdbfile=io.StringIO(input_pdb))
    except Exception as exc:
        raise PrepError(f"Could not read the structure as PDB: {exc}") from exc

    solvated = params.explicit and is_solvated(fixer.topology)
    # PDBFixer's documented order: modified residues (MSE, ...) are converted
    # before heterogens are removed, or they would be removed with them.
    fixer.findMissingResidues()
    if not params.prep.add_missing_residues:
        fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()

    kept = set(_KEPT_BY_PDBFIXER)
    if solvated or (params.explicit and params.prep.keep_crystal_waters):
        kept |= WATER_RESIDUES
    if solvated:
        kept |= set(SOLVENT_IONS)
    if params.explicit and params.prep.keep_metals:
        kept |= SUPPORTED_STRUCTURAL_METALS

    # Optionally keep crystal waters within keep_pocket_waters_within_nm of ligand coords
    kept_water_indices: set[int] = set()
    pocket_r = params.prep.keep_pocket_waters_within_nm
    if (
        params.explicit
        and not solvated
        and not params.prep.keep_crystal_waters
        and pocket_r is not None
        and ligand_coords_nm
    ):
        r2 = pocket_r * pocket_r
        pos_nm = fixer.positions.value_in_unit(unit.nanometer)
        for res in fixer.topology.residues():
            if res.name not in WATER_RESIDUES:
                continue
            ox = next((a for a in res.atoms() if a.element and a.element.symbol == "O"), None)
            if ox is None:
                continue
            wx, wy, wz = pos_nm[ox.index]
            if any((wx - lx) ** 2 + (wy - ly) ** 2 + (wz - lz) ** 2 <= r2 for lx, ly, lz in ligand_coords_nm):
                kept_water_indices.add(res.index)
        prep_meta["kept_pocket_waters"] = len(kept_water_indices)

    to_delete = [
        residue
        for residue in fixer.topology.residues()
        if residue.name not in kept and residue.index not in kept_water_indices
    ]
    removed = Counter(residue.name for residue in to_delete)
    if to_delete:
        modeller = Modeller(fixer.topology, fixer.positions)
        del_indices = {r.index for r in to_delete}
        modeller.delete([r for r in modeller.topology.residues() if r.index in del_indices])
        _set_model(fixer, modeller)

    kept_metals = [
        f"{r.chain.id}:{r.name}{r.id}"
        for r in fixer.topology.residues()
        if r.name.upper() in SUPPORTED_STRUCTURAL_METALS
    ]
    prep_meta["kept_metals"] = kept_metals

    metals = {name: n for name, n in removed.items() if name in METALS}
    others = {name: n for name, n in removed.items()
              if name not in METALS and name not in WATER_RESIDUES and name not in ligand_resnames}
    if metals:
        names = ", ".join(f"{name} x{count}" for name, count in sorted(metals.items()))
        warnings.append({
            "code": "metal_removed",
            "message": f"Removed metal ions, which are not parametrized yet: {names}. If they are structural, "
                       "the protein near them is not reliable in this run.",
        })
    if others:
        names = ", ".join(f"{name} x{count}" for name, count in sorted(others.items()))
        warnings.append({
            "code": "heterogens_removed",
            "message": f"Removed ligands and other heterogens, which are not supported yet: {names}",
        })
    if not any(residue.name in _PROTEIN for residue in fixer.topology.residues()):
        raise PrepError("The structure has no protein residues to simulate.")

    if params.prep.add_missing_atoms:
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()

    breaks = _detect_chain_breaks(fixer.topology, fixer.positions)
    prep_meta["chain_breaks"] = breaks
    prep_meta["capped_termini"] = []
    if breaks and params.prep.cap_termini:
        try:
            capped, cap_warn = _cap_chain_breaks(fixer, breaks)
            prep_meta["capped_termini"] = capped
            warnings.extend(cap_warn)
        except Exception as exc:
            warnings.append({
                "code": "cap_termini_failed",
                "message": f"Detected {len(breaks)} internal chain break(s) but ACE/NME capping failed ({exc}); "
                           "continuing without caps.",
            })
    elif breaks:
        warnings.append({
            "code": "chain_breaks_detected",
            "message": f"Detected {len(breaks)} internal chain break(s) ({', '.join(b['after'] + '-' + b['before'] for b in breaks[:4])}); "
                       "enable prep.cap_termini=True or model missing loops near active site.",
        })

    if params.prep.protonation_method == "propka":
        variants, assignments, p_warn = _compute_propka_variants(input_pdb, fixer.topology, fixer.positions, params.prep.ph)
        warnings.extend(p_warn)
        prep_meta["protonation_assignments"] = assignments
        if any(v is not None for v in variants) or prep_meta["capped_termini"]:
            try:
                ff_files = explicit_forcefield_files(params) if params.explicit else implicit_forcefield_files(params)
                ff_tmp = ForceField(*ff_files)
                mod = Modeller(fixer.topology, fixer.positions)
                mod.addHydrogens(ff_tmp, pH=params.prep.ph, variants=variants if any(v is not None for v in variants) else None)
                _set_model(fixer, mod)
            except Exception as exc:
                warnings.append({
                    "code": "propka_apply_fallback",
                    "message": f"Could not apply PROPKA variants via Modeller ({exc}); falling back to PDBFixer.",
                })
                fixer.addMissingHydrogens(params.prep.ph)
        else:
            fixer.addMissingHydrogens(params.prep.ph)
    elif prep_meta["capped_termini"]:
        ff_files = explicit_forcefield_files(params) if params.explicit else implicit_forcefield_files(params)
        ff_tmp = ForceField(*ff_files)
        mod = Modeller(fixer.topology, fixer.positions)
        mod.addHydrogens(ff_tmp, pH=params.prep.ph)
        _set_model(fixer, mod)
    else:
        fixer.addMissingHydrogens(params.prep.ph)

    if solvated:
        warnings.append({
            "code": "solvated_input",
            "message": "The structure already has a periodic box and solvent, so they are used as they are: "
                       "no water or ions were added.",
        })
    return fixer, solvated, warnings, prep_meta


def _solute_indices(topology: Topology) -> list[int]:
    return [atom.index for atom in topology.atoms()
            if atom.residue.name not in WATER_RESIDUES and atom.residue.name not in SOLVENT_IONS]


def _solute_topology(topology: Topology, positions) -> Topology:
    modeller = Modeller(topology, positions)
    modeller.delete([r for r in modeller.topology.residues() if r.name in WATER_RESIDUES or r.name in SOLVENT_IONS])
    return modeller.topology


def _restraint_atoms(topology: Topology, solute: set[int]) -> dict[str, list[int]]:
    heavy, backbone = [], []
    for atom in topology.atoms():
        if atom.index not in solute or atom.element is None or atom.element.symbol == "H":
            continue
        heavy.append(atom.index)
        if atom.residue.name in _PROTEIN and atom.name in BACKBONE_ATOMS:
            backbone.append(atom.index)
    return {"heavy_solute": heavy, "backbone": backbone}


def _add_restraints(system: openmm.System, kinds: set[str], atoms: dict[str, list[int]], positions,
                    periodic: bool) -> None:
    """OpenMM's standard positional-restraint recipe, k * d^2, one force per restraint kind.

    Strengths start at 0; the runner sets them per stage and moves the
    reference positions to the minimized structure.
    """
    distance = "periodicdistance(x, y, z, x0, y0, z0)^2" if periodic else "((x-x0)^2 + (y-y0)^2 + (z-z0)^2)"
    for kind in sorted(kinds):
        parameter = RESTRAINT_PARAMETER[kind]
        force = openmm.CustomExternalForce(f"{parameter}*{distance}")
        force.addGlobalParameter(parameter, 0.0)
        for name in ("x0", "y0", "z0"):
            force.addPerParticleParameter(name)
        for index in atoms[kind]:
            force.addParticle(index, positions[index].value_in_unit(unit.nanometer))
        force.setName(f"restraint_{kind}")
        system.addForce(force)


def _counts_summary(topology: Topology) -> dict[str, Any]:
    counts = _residue_counts(topology)
    return {
        "waters": sum(counts[name] for name in WATER_RESIDUES),
        "ions": {label: counts[name] for name, label in SOLVENT_IONS.items() if counts[name]},
    }


def prepare(structure_pdb: str, params: MDParameters, seed: int = 0,
            ligand_specs: Optional[list[dict[str, Any]]] = None) -> PreparedSystem:
    from . import ligands as ligand_module

    ligands = []
    if ligand_specs:
        if not params.explicit:
            raise PrepError("Protein-ligand systems need explicit solvent; implicit solvent with ligands is "
                            "not supported.")
        try:
            ligands = ligand_module.build(ligand_specs, structure_pdb)
        except ligand_module.LigandError as exc:
            raise PrepError(str(exc)) from exc
    crystal = frozenset(spec["resname"] for spec in ligand_specs or [] if not spec.get("sdf") and spec.get("resname"))
    ligand_coords_nm: list[tuple[float, float, float]] = []
    for lig in ligands:
        try:
            _, lpos = ligand_module.openmm_topology(lig)
            for p in lpos.value_in_unit(unit.nanometer):
                ligand_coords_nm.append((float(p[0]), float(p[1]), float(p[2])))
        except Exception:
            pass
    fixer, solvated, warnings, prep_meta = fix(structure_pdb, params, crystal, ligand_coords_nm=ligand_coords_nm)
    if ligands and solvated:
        raise PrepError("Ligands on an already-solvated structure are not supported; give the dry receptor.")
    stages = params.active_stages()
    kinds = {stage.restraint for stage in stages if stage.restraint != "none"}

    if params.explicit:
        prepared = _explicit(fixer, params, solvated, seed, ligands)
        if params.prep.keep_metals and prep_meta.get("kept_metals"):
            n_mrest = _add_metal_coordination_restraints(prepared.system, prepared.topology, prepared.positions)
            prep_meta["metal_coordination_restraints"] = n_mrest
    else:
        prepared = _implicit(fixer, params)
    prepared.warnings = warnings + prepared.warnings
    prepared.summary.update(prep_meta)
    if kinds:
        _add_restraints(prepared.system, kinds, prepared.restraint_atoms, prepared.positions, prepared.periodic)
    return prepared


def _ligand_summary(system: openmm.System, topology: Topology, solute: list[int], ligands: list[Any],
                    params: MDParameters) -> dict[str, Any]:
    nonbonded = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    net = sum(nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in solute)
    summary: dict[str, Any] = {"net_charge": round(net, 3)}
    if ligands:
        summary["ligands"] = [ligand.summary() for ligand in ligands]
        summary["small_molecule_forcefield"] = params.prep.forcefield.small_molecule
        summary["forcefield_pairing"] = "mixed"
    return summary


def _charge_ligands(ligands: list[Any], forcefield: ForceField, params: MDParameters) -> list[dict[str, str]]:
    from . import ligands as ligand_module

    warnings: list[dict[str, str]] = []
    if not ligands:
        return warnings
    spec = params.prep.ligand
    try:
        ligand_module.assign_charges(ligands, spec.charge_method, spec.nagl_model)
        ligand_module.register(forcefield, ligands, params.prep.forcefield.small_molecule)
    except ligand_module.LigandError as exc:
        raise PrepError(str(exc)) from exc
    for ligand in ligands:
        if abs(ligand.formal_charge) > spec.warn_net_charge_above:
            warnings.append({"code": "ligand_charge", "message": (
                f"Ligand '{ligand.name}' has a formal charge of {ligand.formal_charge:+d}, kept as given "
                "(the docked or CCD protonation state). Check it is the state to simulate.")})
    return warnings


def _finish_ligands(system: openmm.System, topology: Topology, ligands: list[Any]) -> None:
    from . import ligands as ligand_module

    if not ligands:
        return
    try:
        ligand_module.locate(topology, ligands)
        ligand_module.check_charges(system, ligands)
    except ligand_module.LigandError as exc:
        raise PrepError(str(exc)) from exc


def _explicit(fixer: PDBFixer, params: MDParameters, solvated: bool, seed: int,
              ligands: Optional[list[Any]] = None) -> PreparedSystem:
    from . import ligands as ligand_module

    ligands = ligands or []
    files = explicit_forcefield_files(params)
    forcefield = ForceField(*files)
    ligand_warnings = _charge_ligands(ligands, forcefield, params)
    modeller = Modeller(fixer.topology, fixer.positions)
    for ligand in ligands:
        modeller.add(*ligand_module.openmm_topology(ligand))
    before = _counts_summary(modeller.topology)
    solvent = params.solvent.explicit
    if not solvated:
        options: dict[str, Any] = {
            "model": "tip3p",  # Modeller's TIP3P box; TIP3P-FB parameters come from the force field
            "positiveIon": solvent.positive_ion,
            "negativeIon": solvent.negative_ion,
            "ionicStrength": solvent.ionic_strength_molar * unit.molar,
            "neutralize": solvent.neutralize,
        }
        if solvent.sizing == "padding":
            options.update(padding=solvent.padding_nm * unit.nanometer, boxShape=solvent.box_shape)
        elif solvent.sizing == "box_size":
            options.update(boxVectors=box_vectors(solvent.box_size_nm, solvent.box_shape))
        else:
            options.update(numAdded=solvent.num_waters, boxShape=solvent.box_shape)
        try:
            modeller.addSolvent(forcefield, **options)
        except Exception as exc:
            raise PrepError(f"Could not solvate the structure: {exc}") from exc

    system, barostat_index = build_explicit_system(forcefield, modeller.topology, params, seed)
    _finish_ligands(system, modeller.topology, ligands)

    topology, positions = modeller.topology, modeller.positions
    solute = _solute_indices(topology)
    after = _counts_summary(topology)
    a, b, c = topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer)
    summary = {
        "solvent": "explicit",
        "solvated_input": solvated,
        "box_shape": "as given" if solvated else solvent.box_shape,
        "box_volume_nm3": round(a[0] * b[1] * c[2], 2),
        "waters": after["waters"],
        "waters_added": after["waters"] - before["waters"],
        "ions": after["ions"],
        "atoms": topology.getNumAtoms(),
        "solute_atoms": len(solute),
        **_ligand_summary(system, topology, solute, ligands, params),
    }
    if ligands:
        files = files + [params.prep.forcefield.small_molecule]
    return PreparedSystem(
        topology, positions, system, topology.getNumAtoms(),
        warnings=ligand_warnings,
        solute_indices=solute,
        solute_topology=_solute_topology(topology, positions),
        restraint_atoms=_restraint_atoms(topology, set(solute)),
        barostat_index=barostat_index,
        forcefield=files,
        summary=summary,
        ligands=ligands,
        residue_map=extract_solute_residue_map(topology),
    )


def explicit_forcefield_files(params: MDParameters) -> list[str]:
    return [params.prep.forcefield.protein, params.prep.forcefield.water]


def implicit_forcefield_files(params: MDParameters) -> list[str]:
    return [params.prep.forcefield.implicit_protein, _IMPLICIT_XML[params.solvent.implicit.model]]


def build_explicit_system(forcefield: ForceField, topology: Topology, params: MDParameters, seed: int,
                          barostat: bool = True) -> tuple[openmm.System, Optional[int]]:
    """PME system for a solvated topology, plus the barostat (its index, or None without one)."""
    system_spec = params.system
    try:
        system = forcefield.createSystem(
            topology,
            nonbondedMethod=_NONBONDED[system_spec.nonbonded_method],
            nonbondedCutoff=system_spec.nonbonded_cutoff_nm * unit.nanometer,
            ewaldErrorTolerance=system_spec.ewald_error_tolerance,
            constraints=_CONSTRAINTS[system_spec.constraints],
            rigidWater=system_spec.rigid_water,
            hydrogenMass=system_spec.hydrogen_mass_amu * unit.amu,
        )
    except ValueError as exc:  # usually a residue the force field has no template for
        raise PrepError(f"The force field could not parametrize this structure: {exc}") from exc
    for force in system.getForces():
        if isinstance(force, openmm.NonbondedForce):
            force.setUseDispersionCorrection(system_spec.use_dispersion_correction)
    if not barostat:
        return system, None
    force = openmm.MonteCarloBarostat(
        params.barostat.pressure_bar * unit.bar,
        params.integrator.temperature_k * unit.kelvin,
        params.barostat.frequency_steps,
    )
    force.setRandomNumberSeed(seed)
    return system, system.addForce(force)


def build_implicit_system(topology: Topology, params: MDParameters) -> openmm.System:
    implicit = params.solvent.implicit
    forcefield = ForceField(*implicit_forcefield_files(params))
    kwargs = {
        "constraints": _CONSTRAINTS[params.system.constraints],
        "hydrogenMass": params.system.hydrogen_mass_amu * unit.amu,
        "soluteDielectric": implicit.solute_dielectric,
        "solventDielectric": implicit.solvent_dielectric,
        "implicitSolventKappa": debye_kappa(
            implicit.implicit_salt_molar, implicit.solvent_dielectric, params.integrator.temperature_k
        ),
    }
    if implicit.nonbonded_method == "CutoffNonPeriodic":
        kwargs["nonbondedMethod"] = CutoffNonPeriodic
        kwargs["nonbondedCutoff"] = implicit.nonbonded_cutoff_nm * unit.nanometer
    else:
        kwargs["nonbondedMethod"] = NoCutoff
    try:
        return forcefield.createSystem(topology, **kwargs)
    except ValueError as exc:  # usually a residue the force field has no template for
        raise PrepError(f"The force field could not parametrize this structure: {exc}") from exc


def _implicit(fixer: PDBFixer, params: MDParameters) -> PreparedSystem:
    implicit = params.solvent.implicit
    files = implicit_forcefield_files(params)
    system = build_implicit_system(fixer.topology, params)
    topology = fixer.topology
    solute = list(range(topology.getNumAtoms()))
    return PreparedSystem(
        topology, fixer.positions, system, topology.getNumAtoms(),
        solute_indices=solute,
        solute_topology=topology,
        restraint_atoms=_restraint_atoms(topology, set(solute)),
        forcefield=files,
        summary={"solvent": "implicit", "model": implicit.model, "atoms": topology.getNumAtoms(),
                 "solute_atoms": len(solute)},
        residue_map=extract_solute_residue_map(topology),
    )


def ion_indices(topology: Topology) -> list[int]:
    return [atom.index for atom in topology.atoms() if atom.residue.name in SOLVENT_IONS]


def load_prepared(system_pdb: str, params: MDParameters, seed: int, barostat: bool,
                  ligands_sdf: Optional[str] = None) -> PreparedSystem:
    """An already-prepared system (an MDeq's system.pdb) rebuilt with the same force field and settings.

    No PDBFixer and no solvation: the atoms are exactly the ones the MDeq ran, which
    is what makes a production run continue the equilibration rather than a new one.

    ``params.production.restraint`` adds the same positional restraints the
    equilibration stages use. The reference is this system's own coordinates --
    the end of the equilibration -- because that is the structure a hydration
    map is reported against, and there is no minimization here to anchor to.
    """
    from openmm.app import PDBFile

    try:
        pdb = PDBFile(io.StringIO(system_pdb))
    except Exception as exc:
        raise PrepError(f"Could not read the system as PDB: {exc}") from exc
    topology, positions = pdb.topology, pdb.positions
    periodic = topology.getPeriodicBoxVectors() is not None
    ligands = []
    if ligands_sdf:
        from . import ligands as ligand_module

        try:
            ligands = ligand_module.from_charged_sdf(ligands_sdf)
        except ligand_module.LigandError as exc:
            raise PrepError(str(exc)) from exc
    if params.explicit:
        if not periodic:
            raise PrepError("An explicit-solvent run needs a system with a periodic box (an MDeq's system.pdb).")
        files = explicit_forcefield_files(params)
        forcefield = ForceField(*files)
        if ligands:
            from . import ligands as ligand_module

            ligand_module.register(forcefield, ligands, params.prep.forcefield.small_molecule)
            files = files + [params.prep.forcefield.small_molecule]
        system, barostat_index = build_explicit_system(forcefield, topology, params, seed, barostat)
        _finish_ligands(system, topology, ligands)
        if params.prep.keep_metals:
            _add_metal_coordination_restraints(system, topology, positions)
    elif ligands:
        raise PrepError("Protein-ligand systems need explicit solvent.")
    else:
        files = implicit_forcefield_files(params)
        system, barostat_index = build_implicit_system(topology, params), None
    solute = _solute_indices(topology)
    counts = _counts_summary(topology)
    restraint_atoms = _restraint_atoms(topology, set(solute))
    if params.production.restraint != "none":
        _add_restraints(system, {params.production.restraint}, restraint_atoms, positions, periodic)
    residue_map = parse_residue_map_remarks(system_pdb) or extract_solute_residue_map(topology)
    return PreparedSystem(
        topology, positions, system, topology.getNumAtoms(),
        solute_indices=solute,
        solute_topology=_solute_topology(topology, positions),
        restraint_atoms=restraint_atoms,
        barostat_index=barostat_index,
        forcefield=files,
        summary={"solvent": params.solvent.model, "atoms": topology.getNumAtoms(), "solute_atoms": len(solute),
                 "waters": counts["waters"], "ions": counts["ions"],
                 **({"ligands": [ligand.summary() for ligand in ligands]} if ligands else {})},
        ligands=ligands,
        residue_map=residue_map,
    )
