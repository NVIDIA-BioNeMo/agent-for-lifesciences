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

"""Protein-ligand systems: how a ligand becomes parameters, and the checks on it."""

import copy
import io
import time
from pathlib import Path

import numpy as np
import openmm
import pytest
from openmm import unit
from rdkit import Chem
from rdkit.Chem import AllChem

from app import ligands as ligand_module
from app.analysis import ligand_rmsd, pocket_fit
from app.defaults import resolve, resolve_production
from app.jobs import COMPLETED, JobQueue
from app.ligands import Ligand, LigandError, assign_charges, from_charged_sdf, from_crystal, from_sdf
from app.prep import PrepError, load_prepared, prepare
from app.runner import OUTPUT_FILES

from .conftest import TINY_EXPLICIT
from .test_production import TINY_PRODUCTION, wait

T4L = (Path(__file__).parent / "181l.pdb").read_text()
BENZENE = [{"resname": "BNZ", "smiles": "c1ccccc1"}]
IMATINIB = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"


def posed_sdf(smiles: str, hydrogens: bool = True) -> str:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    return Chem.MolToMolBlock(mol if hydrogens else Chem.RemoveHs(mol))


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(ligand_module, "CACHE_DIR", tmp_path / "ligand-cache")
    yield


def _system_charges(system, indices):
    nonbonded = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    return np.array([nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in indices])


def test_nagl_charges_are_the_ones_the_system_uses(tmp_path):
    prepared = prepare(T4L, resolve(), seed=3, ligand_specs=BENZENE)
    [ligand] = prepared.ligands
    expected = ligand.molecule.partial_charges.m_as("elementary_charge")
    assert np.allclose(_system_charges(prepared.system, ligand.atom_indices), expected, atol=1e-6)
    assert abs(expected.sum()) < 1e-3 and ligand.charge_method == "nagl"
    assert ligand.charge_model == "openff-gnn-am1bcc-1.0.0.pt"
    summary = prepared.summary
    assert summary["ligands"][0]["resname"] == "BNZ" and summary["ligands"][0]["heavy_atoms"] == 6
    assert summary["small_molecule_forcefield"] == "openff-2.3.0" and summary["forcefield_pairing"] == "mixed"
    assert prepared.forcefield == ["amberfb15.xml", "tip3pfb.xml", "openff-2.3.0"]
    assert summary["net_charge"] == pytest.approx(round(summary["net_charge"]))  # integral
    assert not [w for w in prepared.warnings if w["code"] == "heterogens_removed" and "BNZ" in w["message"]]


def test_a_charged_drug_keeps_its_formal_charge_and_hits_the_cache_the_second_time():
    protonated = "Cc1ccc(NC(=O)c2ccc(C[NH+]3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
    first = [Ligand(molecule=from_sdf(posed_sdf(protonated), "imatinib"), resname="L01", name="imatinib",
                    source="sdf")]
    assign_charges(first, "nagl", "openff-gnn-am1bcc-1.0.0.pt")
    again = [Ligand(molecule=from_sdf(posed_sdf(protonated), "imatinib"), resname="L01", name="imatinib",
                    source="sdf")]
    assign_charges(again, "nagl", "openff-gnn-am1bcc-1.0.0.pt")

    assert first[0].formal_charge == 1 and not first[0].charges_cached and again[0].charges_cached
    assert first[0].molecule.partial_charges.m_as("elementary_charge").sum() == pytest.approx(1.0, abs=1e-3)
    assert again[0].charge_seconds < 0.5
    # Same charges per atom, whatever the atom order of the second copy.
    assert sorted(np.round(first[0].molecule.partial_charges.m_as("elementary_charge"), 5)) == \
        sorted(np.round(again[0].molecule.partial_charges.m_as("elementary_charge"), 5))


def test_am1bcc_is_an_opt_in_with_its_own_cache_entry():
    nagl = [Ligand(molecule=from_sdf(posed_sdf("c1ccccc1O"), "phenol"), resname="L01", name="phenol", source="sdf")]
    am1bcc = [Ligand(molecule=from_sdf(posed_sdf("c1ccccc1O"), "phenol"), resname="L01", name="phenol", source="sdf")]
    assign_charges(nagl, "nagl", "openff-gnn-am1bcc-1.0.0.pt")
    assign_charges(am1bcc, "am1bcc", "openff-gnn-am1bcc-1.0.0.pt")
    assert not am1bcc[0].charges_cached and am1bcc[0].charge_model == "AmberTools sqm"
    difference = nagl[0].molecule.partial_charges.m_as("elementary_charge") - \
        am1bcc[0].molecule.partial_charges.m_as("elementary_charge")
    assert 0 < np.sqrt((difference ** 2).mean()) < 0.05  # close, and genuinely the other method


def test_sage_and_fb15_combine_alike():
    params = resolve({"prep": {"ligand": {"charge_method": "nagl"}}})
    prepared = prepare(T4L, params, seed=3, ligand_specs=BENZENE)
    nonbonded = next(f for f in prepared.system.getForces() if isinstance(f, openmm.NonbondedForce))
    ligand = set(prepared.ligands[0].atom_indices)
    protein = next(a.index for a in prepared.topology.atoms() if a.residue.name == "ALA" and a.name == "CB")
    # 1-4 pairs: the ratio of the scaled exception to the full Coulomb product is 1/1.2 for both.
    ratios = {"ligand": [], "protein": []}
    for k in range(nonbonded.getNumExceptions()):
        i, j, qq, sigma, epsilon = nonbonded.getExceptionParameters(k)
        if qq.value_in_unit(unit.elementary_charge**2) == 0:
            continue
        qi, qj = (nonbonded.getParticleParameters(n)[0].value_in_unit(unit.elementary_charge) for n in (i, j))
        kind = "ligand" if i in ligand else "protein"
        if (kind == "ligand") == (j in ligand) and abs(qi * qj) > 1e-4:
            ratios[kind].append(qq.value_in_unit(unit.elementary_charge**2) / (qi * qj))
    assert ratios["ligand"] and ratios["protein"]
    assert np.allclose(ratios["ligand"], 1 / 1.2, atol=1e-3) and np.allclose(ratios["protein"], 1 / 1.2, atol=1e-3)
    assert nonbonded.getNonbondedMethod() == openmm.NonbondedForce.PME  # one Lorentz-Berthelot NonbondedForce
    assert protein not in ligand


def test_crystal_ligands_need_a_matching_template_and_sdf_ligands_their_hydrogens():
    molecule = from_crystal(T4L, "BNZ", "c1ccccc1")
    assert molecule.n_atoms == 12
    with pytest.raises(LigandError, match="does not match"):
        from_crystal(T4L, "BNZ", "c1ccncc1")
    with pytest.raises(LigandError, match="copies of BNZ"):
        from_crystal(T4L, "BNZ", "c1ccccc1", chain="B")
    with pytest.raises(LigandError, match="hydrogens are implicit"):
        from_sdf(posed_sdf("c1ccccc1O", hydrogens=False), "phenol")
    with pytest.raises(LigandError, match="Sage does not parametrize"):
        from_sdf(posed_sdf("C[Si](C)(C)C"), "tetramethylsilane")


def _residue_with_hydrogens(smiles: str) -> str:
    """A ligand residue as a deposited co-crystal has it: every hydrogen, no bond orders, no CONECT."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    counts: dict[str, int] = {}
    lines = []
    for atom, (x, y, z) in zip(mol.GetAtoms(), mol.GetConformer().GetPositions()):
        counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
        name = f" {atom.GetSymbol()}{counts[atom.GetSymbol()]:<2}"
        lines.append(f"HETATM{atom.GetIdx() + 1:5d} {name} LIG A 501    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
                     f"          {atom.GetSymbol():>2}")
    return "\n".join(lines) + "\nEND\n"


def test_a_crystal_template_may_be_an_sdf():
    molblock = Chem.MolToMolBlock(Chem.MolFromSmiles("c1ccccc1"))
    assert from_crystal(T4L, "BNZ", molblock).n_atoms == 12


def test_a_template_the_residues_hydrogens_contradict_is_refused_by_atom():
    # The saturated reading of an aromatic ligand, as Chem.MolFromPDBBlock(sanitize=True) produces it: it used to
    # build a molecule with open valences that failed at the charge step as "radical electrons".
    residue = _residue_with_hydrogens("Cc1ccc(C#N)cc1")
    with pytest.raises(LigandError, match=r"disagrees with the structure's hydrogens on \d+ atom"):
        from_crystal(residue, "LIG", "CC1CCC(CN)CC1")
    molecule = from_crystal(residue, "LIG", "Cc1ccc(C#N)cc1")
    assert molecule.n_atoms == Chem.AddHs(Chem.MolFromSmiles("Cc1ccc(C#N)cc1")).GetNumAtoms()


def test_implicit_solvent_with_ligands_is_refused():
    with pytest.raises(PrepError, match="explicit solvent"):
        prepare(T4L, resolve({"solvent": {"model": "implicit"}}), ligand_specs=BENZENE)


def test_the_ligand_is_restrained_with_the_protein():
    prepared = prepare(T4L, resolve(), seed=3, ligand_specs=BENZENE)
    heavy = [i for i in prepared.ligands[0].atom_indices
             if list(prepared.topology.atoms())[i].element.symbol != "H"]
    assert set(heavy) <= set(prepared.restraint_atoms["heavy_solute"])


def test_the_pocket_rmsd_ignores_rigid_motion_and_sees_the_ligand_move():
    prepared = prepare(T4L, resolve(), seed=3, ligand_specs=BENZENE)
    positions = np.array(prepared.positions.value_in_unit(unit.nanometer))
    fit = pocket_fit(prepared.topology, positions, prepared.ligands[0].atom_indices)
    angle = 0.4
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = positions @ rotation.T + np.array([1.0, -2.0, 0.5])
    assert fit.rmsd(moved) == pytest.approx(0.0, abs=1e-6)
    shifted = moved.copy()
    shifted[fit.ligand] += np.array([0.3, 0.0, 0.4])
    assert fit.rmsd(shifted) == pytest.approx(0.5, abs=1e-6)
    assert 3 <= len(fit.fit) < 50
    assert ligand_rmsd(positions, positions, fit.fit, fit.ligand) == pytest.approx(0.0, abs=1e-12)


def test_a_protein_ligand_mdeq_and_its_production_run_share_their_ligand_charges(tmp_path):
    queue = JobQueue(tmp_path)
    eq = wait(queue, queue.submit("MDeq", T4L, resolve(copy.deepcopy(TINY_EXPLICIT)), 3, ligands=BENZENE).id)
    assert eq.status == COMPLETED, eq.error
    ligands_sdf = eq.output_path("ligands").read_text()
    [stored] = from_charged_sdf(ligands_sdf)
    assert stored.resname == "BNZ" and stored.charge_method == "nagl"
    checks = {c["name"]: c for c in eq.result["convergence"]["checks"]}
    assert "ligand_rmsd_nm" in checks and checks["ligand_rmsd_nm"]["value"] < 0.3
    assert eq.result["preparation"]["ligands"][0]["formal_charge"] == 0

    system_pdb = eq.output_path("system").read_text()
    rebuilt = load_prepared(system_pdb, resolve_production(copy.deepcopy(TINY_PRODUCTION)), 5, True, ligands_sdf)
    assert np.allclose(_system_charges(rebuilt.system, rebuilt.ligands[0].atom_indices),
                       stored.molecule.partial_charges.m_as("elementary_charge"), atol=1e-6)

    sm = wait(queue, queue.submit("MDsm", system_pdb, resolve_production(copy.deepcopy(TINY_PRODUCTION)), 5,
                                  state_xml=eq.output_path("checkpoint").read_text(),
                                  ligands=[{"sdf": ligands_sdf}]).id)
    assert sm.status == COMPLETED, sm.error
    assert all("ligand_rmsd_nm_max" in c for c in sm.chunks)
    assert max(c["ligand_rmsd_nm_max"] for c in sm.chunks) < 0.5
    assert sm.output_path("ligands").exists() and sm.result["ligands"][0]["resname"] == "BNZ"
    assert sm.result["viewing_atoms"] == eq.result["preparation"]["solute_atoms"]  # the playback copy has the ligand


def test_the_system_pdb_keeps_the_ligand_bonds(tmp_path):
    from openmm.app import PDBFile

    prepared = prepare(T4L, resolve(), seed=3, ligand_specs=BENZENE)
    buffer = io.StringIO()
    PDBFile.writeFile(prepared.topology, prepared.positions, buffer)
    back = PDBFile(io.StringIO(buffer.getvalue())).topology
    ligand_bonds = [(a, b) for a, b in back.bonds() if a.residue.name == "BNZ" and b.residue.name == "BNZ"]
    assert len(ligand_bonds) == 12  # six ring bonds, six C-H
