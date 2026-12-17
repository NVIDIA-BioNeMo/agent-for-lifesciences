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

"""Small-molecule ligands: from a pose or a crystal residue to force-field parameters.

A ligand becomes an OpenFF ``Molecule`` with explicit hydrogens, bond orders,
formal charges as given and its pose as the conformer. Its partial charges are
computed once (NAGL by default, AM1-BCC on request), cached, and set on the
molecule, so the SMIRNOFF template generator (OpenFF Sage) uses exactly those
charges rather than choosing its own. The generator is registered on the same
``ForceField`` as the protein and water, so solvation, neutralization and
``createSystem`` stay the one Stage 3 path.
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import openmm
from openmm import unit

logger = logging.getLogger(__name__)

CACHE_DIR = Path(os.environ.get("MD_LIGAND_CACHE_DIR", os.environ.get("MD_WORK_DIR", "/tmp/md-jobs"))) / ".ligands"
# Elements OpenFF Sage parametrizes.
SAGE_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
CHARGE_SUM_TOLERANCE = 1e-3


class LigandError(ValueError):
    """A ligand that cannot be prepared; the message says why and what to give instead."""


@dataclass
class Ligand:
    """One ligand copy in the system."""

    molecule: Any                      # openff.toolkit.Molecule, conformer in nm, partial charges set
    resname: str
    name: str
    source: str                        # "sdf" | "crystal"
    charge_method: str = ""
    charge_model: str = ""
    charge_seconds: float = 0.0
    charges_cached: bool = False
    atom_indices: list[int] = field(default_factory=list)  # in the prepared topology

    @property
    def formal_charge(self) -> int:
        return int(round(self.molecule.total_charge.m_as("elementary_charge")))

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "resname": self.resname,
            "source": self.source,
            "atoms": self.molecule.n_atoms,
            "heavy_atoms": sum(1 for a in self.molecule.atoms if a.atomic_number > 1),
            "formal_charge": self.formal_charge,
            "smiles": self.molecule.to_smiles(explicit_hydrogens=False),
            "charge_method": self.charge_method,
            "charge_model": self.charge_model,
            "charge_seconds": round(self.charge_seconds, 2),
            "charges_cached": self.charges_cached,
        }


def _check_elements(rdmol, label: str) -> None:
    unsupported = sorted({a.GetSymbol() for a in rdmol.GetAtoms()} - SAGE_ELEMENTS)
    if unsupported:
        raise LigandError(
            f"{label} contains {', '.join(unsupported)}, which OpenFF Sage does not parametrize "
            "(metals and other elements need custom parameters, not supported yet)."
        )


def _from_rdkit(rdmol, label: str):
    from openff.toolkit import Molecule

    try:
        return Molecule.from_rdkit(rdmol, allow_undefined_stereo=True, hydrogens_are_explicit=True)
    except Exception as exc:
        raise LigandError(f"{label} could not be read as a molecule: {exc}") from exc


def from_sdf(sdf: str, name: str):
    """A posed ligand (e.g. a vina_dock pose SDF): hydrogens and bond orders must already be there."""
    from rdkit import Chem

    rdmol = Chem.MolFromMolBlock(sdf, removeHs=False, sanitize=True)
    if rdmol is None:
        raise LigandError(f"Ligand '{name}': the SDF could not be read.")
    if rdmol.GetNumConformers() == 0 or not rdmol.GetConformer().Is3D():
        raise LigandError(f"Ligand '{name}': the SDF has no 3D pose; give the docked or crystal pose.")
    missing = sum(atom.GetNumImplicitHs() for atom in rdmol.GetAtoms())
    if missing:
        raise LigandError(
            f"Ligand '{name}': {missing} hydrogens are implicit. MD needs every hydrogen explicit, in the "
            "protonation state to simulate (a vina_dock pose_ref has them)."
        )
    _check_elements(rdmol, f"Ligand '{name}'")
    return _from_rdkit(rdmol, f"Ligand '{name}'")


def _read_template(template: str):
    """A template from a SMILES or an SDF molblock (whose leading blank lines are positional)."""
    from rdkit import Chem

    if "M  END" in template:
        return Chem.MolFromMolBlock(template)
    return Chem.MolFromSmiles(template.strip())


def _hydrogen_mismatches(residue, matched) -> list[str]:
    """Atoms whose hydrogen count in the template differs from the residue's own hydrogens, if it has any."""
    counts = [sum(n.GetAtomicNum() == 1 for n in a.GetNeighbors()) for a in residue.GetAtoms()
              if a.GetAtomicNum() > 1]
    if not any(counts):
        return []
    heavy = [a for a in residue.GetAtoms() if a.GetAtomicNum() > 1]
    return [f"{heavy[i].GetPDBResidueInfo().GetName().strip()} ({counts[i]} H in the structure, "
            f"{atom.GetTotalNumHs()} in the template)"
            for i, atom in enumerate(matched.GetAtoms()) if atom.GetTotalNumHs() != counts[i]]


def from_crystal(structure_pdb: str, resname: str, template: str, chain: Optional[str] = None,
                 resnum: Optional[int] = None):
    """A ligand residue of the input structure, with bond orders and hydrogens from a template (SMILES or SDF).

    When the residue carries hydrogens, the template's must agree with them atom by atom: a template of
    another molecule (a saturated reading of the PDB, say) is refused here, naming the atoms, rather than
    built into one with open valences that fails later at the charge step.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    label = f"Ligand {resname}" + (f" {chain}{resnum}" if chain or resnum else "")
    complex_mol = Chem.MolFromPDBBlock(structure_pdb, removeHs=False, sanitize=False)
    if complex_mol is None:
        raise LigandError("The structure could not be read to extract the ligand.")
    by_residue = Chem.SplitMolByPDBResidues(complex_mol)
    if resname not in by_residue:
        raise LigandError(f"{label}: no residue named {resname} in the structure (fetch it with keep_ligands=true).")
    copies = Chem.GetMolFrags(by_residue[resname], asMols=True, sanitizeFrags=False)

    def where(fragment):
        info = fragment.GetAtomWithIdx(0).GetPDBResidueInfo()
        return info.GetChainId().strip(), info.GetResidueNumber()

    chosen = [c for c in copies if (chain is None or where(c)[0] == chain) and (resnum is None or where(c)[1] == resnum)]
    if not chosen:
        found = ", ".join(f"{c}{n}" for c, n in (where(f) for f in copies))
        raise LigandError(f"{label}: not found; copies of {resname} in the structure: {found}.")
    residue = Chem.RemoveHs(chosen[0], sanitize=False)
    for atom in residue.GetAtoms():
        # RemoveHs keeps the file's hydrogens as explicit counts; the template supplies them instead, so an
        # atom never ends up with the file's count and the template's bonds.
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(False)
    template_mol = _read_template(template)
    if template_mol is None:
        raise LigandError(f"{label}: the template could not be read as a SMILES or an SDF.")
    try:
        ligand = AllChem.AssignBondOrdersFromTemplate(template_mol, residue)
    except Exception as exc:
        raise LigandError(
            f"{label}: the template does not match the residue's atoms ({exc}). Check it (the RCSB chemical "
            "component definition, or where the user's template came from) against the residue."
        ) from exc
    mismatches = _hydrogen_mismatches(chosen[0], ligand)
    if mismatches:
        raise LigandError(
            f"{label}: the template disagrees with the structure's hydrogens on {len(mismatches)} atom(s): "
            f"{', '.join(mismatches[:6])}{', ...' if len(mismatches) > 6 else ''}. It is a different molecule or "
            "protonation state; prepare the ligand with prepare_crystal_ligand, or check where the template "
            "came from."
        )
    ligand = Chem.AddHs(ligand, addCoords=True)
    _check_elements(ligand, label)
    return _from_rdkit(ligand, label)


def _cache_key(molecule, method: str, model: str) -> str:
    return f"{molecule.to_inchikey(fixed_hydrogens=True)}|{method}|{model}"


def _load_cache(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def _save_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(cache))
    os.replace(temporary, path)


def assign_charges(ligands: list[Ligand], method: str, model: str, cache_dir: Optional[Path] = None) -> None:
    """Set partial charges on every ligand: from the cache when this molecule was charged before."""
    from openff.toolkit import Molecule
    from openff.toolkit.utils.ambertools_wrapper import AmberToolsToolkitWrapper
    from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper
    from openff.units import unit as off_unit

    path = (cache_dir or CACHE_DIR) / "charges.json"
    cache = _load_cache(path)
    for ligand in ligands:
        molecule = ligand.molecule
        ligand.charge_method, ligand.charge_model = method, model if method == "nagl" else "AmberTools sqm"
        key = _cache_key(molecule, method, ligand.charge_model)
        started = time.monotonic()
        entry = cache.get(key)
        if entry is not None:
            reference = Molecule.from_mapped_smiles(entry["mapped_smiles"], allow_undefined_stereo=True)
            same, mapping = Molecule.are_isomorphic(molecule, reference, return_atom_map=True)
            if same:
                charges = [entry["charges"][mapping[i]] for i in range(molecule.n_atoms)]
                molecule.partial_charges = np.array(charges) * off_unit.elementary_charge
                ligand.charges_cached = True
        if not ligand.charges_cached:
            try:
                if method == "nagl":
                    molecule.assign_partial_charges(model, toolkit_registry=NAGLToolkitWrapper())
                else:
                    molecule.assign_partial_charges("am1bcc", toolkit_registry=AmberToolsToolkitWrapper())
            except Exception as exc:
                raise LigandError(f"Ligand '{ligand.name}': {method} charges failed: {exc}") from exc
            cache[key] = {"mapped_smiles": molecule.to_smiles(mapped=True),
                          "charges": molecule.partial_charges.m_as("elementary_charge").tolist()}
            _save_cache(path, cache)
        ligand.charge_seconds = time.monotonic() - started
        total = float(molecule.partial_charges.m_as("elementary_charge").sum())
        if abs(total - ligand.formal_charge) > CHARGE_SUM_TOLERANCE:
            raise LigandError(f"Ligand '{ligand.name}': charges sum to {total:.4f}, not its formal charge "
                              f"{ligand.formal_charge}.")


def register(forcefield, ligands: list[Ligand], small_molecule_forcefield: str,
             cache_dir: Optional[Path] = None) -> None:
    """Teach ``forcefield`` the ligands, with OpenFF parameters and the charges already set on them.

    The generator's own template cache is keyed by molecule only, so it is kept
    per force field and charge method: a cached template never carries another
    method's charges.
    """
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator

    if not ligands:
        return
    method = ligands[0].charge_method or "preset"
    cache_dir = cache_dir or CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"smirnoff-{small_molecule_forcefield}-{method}.json"
    generator = SMIRNOFFTemplateGenerator(
        molecules=[ligand.molecule for ligand in ligands], forcefield=small_molecule_forcefield, cache=str(cache)
    )
    forcefield.registerTemplateGenerator(generator.generator)


def openmm_topology(ligand: Ligand):
    """The ligand as an OpenMM topology of one named residue, and its pose.

    Built here rather than with ``Molecule.to_topology().to_openmm()``, which
    groups atoms by their PDB metadata: a crystal ligand's heavy atoms carry
    residue information and the hydrogens added to it do not, so it would come
    out as two residues.
    """
    from openmm.app import Element, Topology

    topology = Topology()
    residue = topology.addResidue(ligand.resname, topology.addChain())
    atoms = []
    counts: dict[str, int] = {}
    for atom in ligand.molecule.atoms:
        symbol = atom.symbol
        counts[symbol] = counts.get(symbol, 0) + 1
        atoms.append(topology.addAtom(f"{symbol}{counts[symbol]}"[:4], Element.getByAtomicNumber(atom.atomic_number),
                                      residue))
    for bond in ligand.molecule.bonds:
        topology.addBond(atoms[bond.atom1_index], atoms[bond.atom2_index])
    return topology, ligand.molecule.conformers[0].to_openmm()


def locate(topology, ligands: list[Ligand]) -> None:
    """Record each ligand's atom indices in the prepared topology (by residue name, in order)."""
    residues = [r for r in topology.residues()]
    by_name: dict[str, list] = {}
    for residue in residues:
        by_name.setdefault(residue.name, []).append(residue)
    taken: dict[str, int] = {}
    for ligand in ligands:
        copies = by_name.get(ligand.resname) or []
        index = taken.get(ligand.resname, 0)
        if index >= len(copies):
            raise LigandError(f"Ligand '{ligand.name}' ({ligand.resname}) is missing from the prepared system.")
        taken[ligand.resname] = index + 1
        ligand.atom_indices = [atom.index for atom in copies[index].atoms()]


def check_charges(system: openmm.System, ligands: list[Ligand]) -> None:
    """The System must carry exactly the charges set on the ligands, not ones a library chose."""
    nonbonded = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    for ligand in ligands:
        actual = np.array([nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                           for i in ligand.atom_indices])
        expected = ligand.molecule.partial_charges.m_as("elementary_charge")
        if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-5):
            raise LigandError(f"Ligand '{ligand.name}': the system's charges differ from the {ligand.charge_method} "
                              "charges computed for it.")


def to_sdf(ligands: list[Ligand], positions_nm: Optional[np.ndarray] = None) -> str:
    """All ligands as one SDF: coordinates (final frame if given), per-atom partial charges, provenance tags."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    buffer = io.StringIO()
    writer = Chem.SDWriter(buffer)
    for ligand in ligands:
        rdmol = ligand.molecule.to_rdkit()
        if positions_nm is not None and ligand.atom_indices:
            conformer = rdmol.GetConformer()
            for i, index in enumerate(ligand.atom_indices):
                x, y, z = positions_nm[index] * 10.0
                conformer.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
        charges = ligand.molecule.partial_charges.m_as("elementary_charge")
        for atom, charge in zip(rdmol.GetAtoms(), charges):
            atom.SetDoubleProp("PartialCharge", float(charge))
        Chem.CreateAtomDoublePropertyList(rdmol, "PartialCharge")
        rdmol.SetProp("_Name", ligand.name)
        for key, value in (("resname", ligand.resname), ("source", ligand.source),
                           ("charge_method", ligand.charge_method), ("charge_model", ligand.charge_model)):
            rdmol.SetProp(key, value)
        writer.write(rdmol)
    writer.close()
    return buffer.getvalue()


def from_charged_sdf(sdf: str) -> list[Ligand]:
    """Ligands written by ``to_sdf``, with their stored charges (an MDsm continuing an MDeq)."""
    from openff.units import unit as off_unit
    from rdkit import Chem

    ligands = []
    supplier = Chem.ForwardSDMolSupplier(io.BytesIO(sdf.encode()), removeHs=False)
    for rdmol in supplier:
        if rdmol is None:
            raise LigandError("The stored ligands could not be read.")
        molecule = _from_rdkit(rdmol, rdmol.GetProp("_Name"))
        try:
            charges = [atom.GetDoubleProp("PartialCharge") for atom in rdmol.GetAtoms()]
        except KeyError as exc:
            raise LigandError("The stored ligands carry no partial charges.") from exc
        molecule.partial_charges = np.array(charges) * off_unit.elementary_charge
        ligands.append(Ligand(molecule=molecule, resname=rdmol.GetProp("resname"), name=rdmol.GetProp("_Name"),
                              source=rdmol.GetProp("source"), charge_method=rdmol.GetProp("charge_method"),
                              charge_model=rdmol.GetProp("charge_model"), charges_cached=True))
    return ligands


def residue_name(index: int, requested: Optional[str] = None) -> str:
    return (requested or f"L{index + 1:02d}").upper()[:3]


def build(specs: list[dict[str, Any]], structure_pdb: str) -> list[Ligand]:
    """Ligands from request specs: ``{sdf, name}`` or ``{resname, chain, resnum, template}``.

    ``template`` is a SMILES or an SDF molblock; ``smiles`` is accepted for it, as older backends send.
    """
    ligands = []
    used: set[str] = set()
    for index, spec in enumerate(specs):
        if spec.get("sdf"):
            name = spec.get("name") or f"ligand {index + 1}"
            molecule = from_sdf(spec["sdf"], name)
            resname, source = residue_name(index, spec.get("resname")), "sdf"
        else:
            template = spec.get("template") or spec.get("smiles")
            if not spec.get("resname") or not template:
                raise LigandError("A crystal ligand needs resname and a template (the backend fills it from the CCD "
                                  "or the template reference).")
            molecule = from_crystal(structure_pdb, spec["resname"], template, spec.get("chain"),
                                    spec.get("resnum"))
            name = spec.get("name") or spec["resname"]
            resname, source = residue_name(index, spec["resname"]), "crystal"
        if resname in used:
            resname = residue_name(index)
        used.add(resname)
        molecule.name = name
        ligands.append(Ligand(molecule=molecule, resname=resname, name=name, source=source))
    return ligands
