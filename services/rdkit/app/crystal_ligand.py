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

"""A ligand residue of a structure, as a molecule ready for MD.

A ligand in a PDB file is coordinates, not chemistry: no bond orders, often no
hydrogens, sometimes two conformations. Reading one with
``Chem.MolFromPDBBlock(..., sanitize=True)`` makes every bond single and fills the
valences with invented hydrogens, so aromatic rings come back saturated and a
nitrile as CH2-NH2 -- a molecule that sanitizes cleanly and is the wrong one. An
agent then passed exactly that as the template for an MD run, and the failure
surfaced as "radical electrons" at the charge step.

The chemistry here is RDKit's, from one of two sources:

- a template (the compound's SDF or SMILES, from the user, their registry or the
  CCD), matched onto the residue with ``AssignBondOrdersFromTemplate`` and checked
  against any hydrogens the file has;
- the residue's own hydrogens, when the file has all of them, through
  ``rdDetermineBonds.DetermineBondOrders``.

A residue with neither -- heavy atoms only and no template -- is refused, as is
anything the file contradicts. Each refusal carries a ``status`` naming what is
needed, so the caller asks for it instead of guessing.

``DetermineBondOrders`` takes the net charge as an input, and at a wrong one it
still builds a charge-separated structure (an amide C=O as C(-)-O(-) at -2). So
the charge is never chosen here: it is the caller's, 0 unless given.
"""

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdDetermineBonds, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from .carve import _read_template

logger = logging.getLogger(__name__)

DEFAULT_CHARGE = 0

# Scanned only to tell the caller which charges RDKit could build when the
# requested one fails -- most are artefacts, so none is ever picked from here.
REPORTED_CHARGES = (0, -1, 1, -2, 2, -3, 3, -4, 4)

# Plane-fit RMS above which a ring RDKit calls aromatic is reported as not flat.
FLAT_RING_RMS = 0.1

WATER_NAMES = {"HOH", "WAT", "DOD", "H2O"}


class CrystalLigandError(Exception):
    """The residue cannot be turned into a molecule; ``status`` says what is needed."""

    def __init__(self, status: str, message: str, details: Optional[dict[str, Any]] = None):
        super().__init__(message)
        self.status = status
        self.details = details or {}


@dataclass
class PreparedLigand:
    mol: Chem.Mol
    source: str
    residue: dict[str, Any]
    altlocs: list[dict[str, Any]]
    checks: list[dict[str, Any]]
    warnings: list[str]
    other_heterogens: dict[str, int]

    def report(self) -> dict[str, Any]:
        mol = self.mol
        atoms = _atom_table(mol)
        centres = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
        return {
            "sdf": Chem.MolToMolBlock(mol),
            "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
            "inchikey": Chem.MolToInchiKey(mol),
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "formal_charge": Chem.GetFormalCharge(mol),
            "charged_atoms": [row["name"] for row in atoms if row["formal_charge"]],
            "heavy_atoms": mol.GetNumHeavyAtoms(),
            "num_atoms": mol.GetNumAtoms(),
            "stereocentres": {_name(mol.GetAtomWithIdx(i)): label for i, label in centres},
            "source": self.source,
            "residue": self.residue,
            "altlocs": self.altlocs,
            "checks": self.checks,
            "warnings": self.warnings,
            "other_heterogens": self.other_heterogens,
            "atoms": atoms,
        }


# ---------------------------------------------------------------------------- reading the residue
def _residue_lines(pdb: str, resname: str, chain: Optional[str],
                   resnum: Optional[int]) -> tuple[list[str], dict[str, Any]]:
    records = [l for l in pdb.splitlines() if l.startswith(("ATOM", "HETATM"))]
    if not records:
        raise CrystalLigandError("unreadable", "The structure has no ATOM or HETATM records; it must be a PDB file.")
    lines = [l for l in records if l[17:20].strip() == resname]
    copies = sorted({(l[21], int(l[22:26]), l[26]) for l in lines})
    if not copies:
        present = sorted({l[17:20].strip() for l in records if l.startswith("HETATM")} - WATER_NAMES)
        raise CrystalLigandError("not_found", f"No residue named {resname} in the structure. Heterogen residues "
                                 f"present: {', '.join(present) or 'none'}.", {"heterogens": present})
    chosen = [c for c in copies if (chain is None or c[0] == chain) and (resnum is None or c[1] == resnum)]
    if len(chosen) != 1:
        found = ", ".join(f"{c}{n}{i.strip()}" for c, n, i in copies)
        raise CrystalLigandError("ambiguous_residue" if chosen else "not_found",
                                 f"{resname}: {'several' if chosen else 'no'} copies match; copies are {found}. "
                                 "Give chain and resnum.", {"copies": found})
    c, n, icode = chosen[0]
    picked = [l for l in lines if (l[21], int(l[22:26]), l[26]) == (c, n, icode)]
    return picked, {"resname": resname, "chain": c.strip() or None, "resnum": n}


def _split_altlocs(lines: list[str]) -> dict[str, list[str]]:
    """Altloc id -> the residue's atoms in that conformer; atoms without an altloc are in every one."""
    ids = sorted({l[16] for l in lines if l[16] != " "})
    if not ids:
        return {" ": lines}
    return {a: [l for l in lines if l[16] in (" ", a)] for a in ids}


def _occupancy(lines: list[str]) -> float:
    values = [float(l[54:60]) for l in lines if l[54:60].strip()]
    return round(float(np.mean(values)), 2) if values else 1.0


def _read(lines: list[str]) -> Chem.Mol:
    """One conformer, bonded by proximity, every bond single, no charge or hydrogen beyond the file's."""
    block = "\n".join(l[:16] + " " + l[17:] for l in lines) + "\nEND\n"
    mol = Chem.MolFromPDBBlock(block, removeHs=False, sanitize=False, proximityBonding=True)
    if mol is None:
        raise CrystalLigandError("unreadable", "RDKit could not read the residue.")
    for atom in mol.GetAtoms():
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        atom.SetFormalCharge(0)
    return mol


def _name(atom: Chem.Atom) -> str:
    info = atom.GetPDBResidueInfo()
    return info.GetName().strip() if info else f"{atom.GetSymbol()}{atom.GetIdx() + 1}"


def _without_hydrogens(mol: Chem.Mol) -> Chem.Mol:
    heavy = Chem.RWMol(mol)
    for idx in sorted((a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1), reverse=True):
        heavy.RemoveAtom(idx)
    return heavy.GetMol()


# ---------------------------------------------------------------------------- chemistry
def _at_charge(mol: Chem.Mol, charge: int) -> tuple[Optional[Chem.Mol], str]:
    """The molecule rdDetermineBonds builds at ``charge`` from the file's atoms, or why it could not."""
    trial = Chem.Mol(mol)
    try:
        rdDetermineBonds.DetermineBondOrders(trial, charge=charge)
        Chem.SanitizeMol(trial)
    except Exception as exc:  # RDKit raises several types; the text is what the caller needs
        return None, (str(exc).strip().splitlines() or [type(exc).__name__])[0][:200]
    radicals = Descriptors.NumRadicalElectrons(trial)
    if radicals:
        return None, f"{radicals} radical electrons"
    if sum(a.GetNumImplicitHs() for a in trial.GetAtoms()):
        return None, "it needed hydrogens the file does not have"
    return trial, ""


def _perceive(mol: Chem.Mol, expected_charge: Optional[int]) -> tuple[Chem.Mol, list[str]]:
    charge = DEFAULT_CHARGE if expected_charge is None else expected_charge
    built, why = _at_charge(mol, charge)
    if built is None:
        others = {}
        for other in REPORTED_CHARGES:
            if other != charge:
                candidate, _ = _at_charge(mol, other)
                if candidate is not None:
                    others[other] = Chem.MolToSmiles(Chem.RemoveHs(candidate))
        if not others:
            raise CrystalLigandError(
                "hydrogens_incomplete",
                f"rdDetermineBonds could not build the residue at net charge {charge:+d} ({why}), nor at any other "
                f"from {min(REPORTED_CHARGES):+d} to {max(REPORTED_CHARGES):+d}. Usually the file is missing "
                "hydrogens (or has only polar ones, as docking output does), so its chemistry cannot be read from "
                "it: a template is needed.",
                {"requested_charge": charge, "reason": why})
        raise CrystalLigandError(
            "charge_mismatch" if expected_charge is not None else "charge_needed",
            f"rdDetermineBonds could not build the residue at net charge {charge:+d} ({why}). It can at "
            f"{', '.join(f'{c:+d}' for c in sorted(others))}, but most of those are charge-separated artefacts: "
            "the net charge is the user's to give, not to pick from this list.",
            {"requested_charge": charge, "reason": why, "rdkit_built_at": {f"{c:+d}": s for c, s in others.items()}})
    notes = []
    if expected_charge is None:
        notes.append(f"net charge assumed {charge:+d}; pass expected_charge if the compound carries another")
    return built, notes


def _from_template(heavy: Chem.Mol, template: Chem.Mol,
                   file_hydrogens: dict[int, int]) -> tuple[Chem.Mol, list[str], list[dict[str, Any]]]:
    bare = Chem.Mol(heavy)
    for atom in bare.GetAtoms():
        atom.SetNoImplicit(False)
    try:
        assigned = AllChem.AssignBondOrdersFromTemplate(template, bare)
    except Exception as exc:
        raise CrystalLigandError("template_mismatch",
                                 f"The template does not match the residue's atoms ({exc}). It is a different "
                                 "molecule; check where it came from.") from exc
    mismatches = []
    for atom in assigned.GetAtoms():
        if file_hydrogens and atom.GetTotalNumHs() != file_hydrogens.get(atom.GetIdx(), 0):
            mismatches.append({"atom": _name(heavy.GetAtomWithIdx(atom.GetIdx())),
                               "template_H": atom.GetTotalNumHs(),
                               "structure_H": file_hydrogens.get(atom.GetIdx(), 0)})
    notes = []
    if not file_hydrogens:
        tautomers = rdMolStandardize.TautomerEnumerator().Enumerate(Chem.RemoveHs(assigned))
        if len(tautomers) > 1:
            notes.append(f"the file has no hydrogens, so it cannot tell {len(tautomers)} tautomers of the template "
                         "apart; the template's form is used as given")
    return Chem.AddHs(assigned, addCoords=True), notes, mismatches


def _flat_ring_issues(mol: Chem.Mol) -> list[str]:
    pos = mol.GetConformer().GetPositions()
    issues = []
    for ring in mol.GetRingInfo().AtomRings():
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            xyz = pos[list(ring)] - pos[list(ring)].mean(axis=0)
            rms = float(np.sqrt(np.mean((xyz @ np.linalg.svd(xyz)[2][-1]) ** 2)))
            if rms > FLAT_RING_RMS:
                issues.append(f"aromatic ring {'-'.join(_name(mol.GetAtomWithIdx(i)) for i in ring)} is not flat "
                              f"(plane RMS {rms:.2f} Å)")
    return issues


def _atom_table(mol: Chem.Mol) -> list[dict[str, Any]]:
    rings = mol.GetRingInfo()
    rows = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        rows.append({
            "name": _name(atom), "element": atom.GetSymbol(), "hydrogens": atom.GetTotalNumHs(),
            "formal_charge": atom.GetFormalCharge(), "aromatic": atom.GetIsAromatic(),
            "hybridization": str(atom.GetHybridization()), "rings": rings.NumAtomRings(atom.GetIdx()),
            "bonds": {_name(n): str(mol.GetBondBetweenAtoms(atom.GetIdx(), n.GetIdx()).GetBondType()).lower()
                      for n in atom.GetNeighbors() if n.GetAtomicNum() > 1},
        })
    return rows


def _other_heterogens(pdb: str, keep: str) -> dict[str, int]:
    seen = {(l[17:20].strip(), l[21], l[22:27]) for l in pdb.splitlines() if l.startswith("HETATM")}
    return dict(Counter(name for name, _, _ in seen if name != keep and name not in WATER_NAMES))


# ---------------------------------------------------------------------------- entry point
def prepare_crystal_ligand(structure_pdb: str, resname: str, chain: Optional[str] = None,
                           resnum: Optional[int] = None, altloc: Optional[str] = None,
                           template: Optional[str] = None, template_source: str = "",
                           expected_charge: Optional[int] = None,
                           _compare_altlocs: bool = True) -> PreparedLigand:
    """The named residue as a molecule with every hydrogen, in its crystal pose.

    Raises:
        CrystalLigandError: with a ``status`` of not_found, ambiguous_residue,
            unreadable, bad_connectivity, needs_template, bad_template,
            template_mismatch, hydrogens_incomplete, charge_needed or charge_mismatch.
    """
    resname = resname.strip().upper()
    lines, residue = _residue_lines(structure_pdb, resname, chain, resnum)
    conformers = _split_altlocs(lines)
    altlocs = [{"id": a.strip() or None, "occupancy": _occupancy([l for l in ls if l[16] == a] or ls)}
               for a, ls in conformers.items()]
    if altloc is None:
        altloc = max(conformers, key=lambda a: (_occupancy([l for l in conformers[a] if l[16] == a]
                                                           or conformers[a]), -ord(a)))
    if altloc not in conformers:
        raise CrystalLigandError("not_found", f"No altloc {altloc!r}; {resname} has "
                                 f"{[r['id'] for r in altlocs]}.")
    residue["altloc"] = altloc.strip() or None

    raw = _read(conformers[altloc])
    unbonded = [_name(a) for a in raw.GetAtoms() if a.GetAtomicNum() == 1 and a.GetDegree() != 1]
    if unbonded:
        raise CrystalLigandError("bad_connectivity", f"Hydrogens {unbonded} are not bonded to exactly one atom.")
    if len(Chem.GetMolFrags(raw)) > 1:
        raise CrystalLigandError("bad_connectivity", f"{resname}'s atoms form more than one fragment.")
    heavy = _without_hydrogens(raw)
    hydrogens_by_name = {_name(a): sum(n.GetAtomicNum() == 1 for n in a.GetNeighbors())
                         for a in raw.GetAtoms() if a.GetAtomicNum() > 1}
    has_hydrogens = raw.GetNumAtoms() > heavy.GetNumAtoms()
    file_hydrogens = {a.GetIdx(): hydrogens_by_name[_name(a)] for a in heavy.GetAtoms()} if has_hydrogens else {}

    warnings: list[str] = []
    checks: list[dict[str, Any]] = []
    if template:
        template_mol = _read_template(template)
        if template_mol is None:
            raise CrystalLigandError("bad_template", "The template could not be read as an SDF or a SMILES.")
        mol, notes, mismatches = _from_template(heavy, template_mol, file_hydrogens)
        warnings.extend(notes)
        if mismatches:
            raise CrystalLigandError(
                "template_mismatch",
                f"The template disagrees with the structure's hydrogens on {len(mismatches)} atom(s), e.g. "
                f"{mismatches[0]['atom']} has {mismatches[0]['structure_H']} in the structure and "
                f"{mismatches[0]['template_H']} in the template. It is a different molecule or protonation state; "
                "check where the template came from.", {"mismatches": mismatches})
        checks.append({"check": "template hydrogens agree with the structure's", "passed": True if has_hydrogens
                       else None, "details": "" if has_hydrogens else "the structure has no hydrogens to compare"})
        source = f"template ({template_source})" if template_source else "template"
    elif not has_hydrogens:
        raise CrystalLigandError(
            "needs_template",
            f"{resname} has no hydrogens and no bond orders, so its chemistry (bond orders, tautomer, protonation) "
            "cannot be read from the file. A template is needed: the compound's SDF or SMILES from the user or "
            "their registry, or its CCD code.", {"heavy_atoms": heavy.GetNumAtoms()})
    else:
        mol, notes = _perceive(raw, expected_charge)
        warnings.extend(notes)
        source = "rdDetermineBonds on the structure's own hydrogens"

    Chem.AssignStereochemistryFrom3D(mol)
    if expected_charge is not None:
        checks.append({"check": f"net charge is the expected {expected_charge:+d}",
                       "passed": Chem.GetFormalCharge(mol) == expected_charge, "details": Chem.GetFormalCharge(mol)})
    flat = _flat_ring_issues(mol)
    checks.append({"check": "aromatic rings are flat", "passed": not flat, "details": flat})

    inchikey = Chem.MolToInchiKey(mol)
    names = {_name(a): a.GetIdx() for a in mol.GetAtoms()}
    for row, conformer in zip(altlocs, conformers):
        row["used"] = conformer == altloc
        if row["used"] or not _compare_altlocs:
            continue
        try:
            other = prepare_crystal_ligand(structure_pdb, resname, chain, resnum, conformer, template,
                                           template_source, expected_charge, _compare_altlocs=False).mol
        except CrystalLigandError as exc:
            row["error"] = str(exc)
            continue
        here, there = mol.GetConformer().GetPositions(), other.GetConformer().GetPositions()
        row["same_molecule"] = Chem.MolToInchiKey(other) == inchikey
        row["max_shift_A"] = round(max((float(np.linalg.norm(here[names[_name(a)]] - there[a.GetIdx()]))
                                        for a in other.GetAtoms()
                                        if a.GetAtomicNum() > 1 and _name(a) in names), default=0.0), 2)
    if len(altlocs) > 1:
        used = next(r for r in altlocs if r["used"])
        others = "; ".join(f"{r['id']} (occupancy {r['occupancy']}"
                           + (f", up to {r['max_shift_A']} Å away" if "max_shift_A" in r else "")
                           + (", a different molecule" if r.get("same_molecule") is False else "") + ")"
                           for r in altlocs if not r["used"])
        warnings.append(f"{len(altlocs)} alternate conformations; using {used['id']} (occupancy "
                        f"{used['occupancy']}); the others: {others}")

    label = f"{resname} {residue['chain'] or ''}{residue['resnum']}" + (f" altloc {residue['altloc']}"
                                                                        if residue["altloc"] else "")
    mol.SetProp("_Name", label)
    return PreparedLigand(mol=mol, source=source, residue=residue, altlocs=altlocs, checks=checks,
                          warnings=warnings, other_heterogens=_other_heterogens(structure_pdb, resname))
