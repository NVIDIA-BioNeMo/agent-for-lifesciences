# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Tier 1.1: pH 7.4 ionization, deterministic seeds, search_mode/preset, and REMARK SMILES."""

from rdkit import Chem

from app.constraints import Constraint, evaluate
from app.docking import parse_vina_output
from app.models import DockAutoRequest, DockLibraryRequest
from app.poses import pose_to_sdf
from app.preparation import (
    enumerate_ligand_states,
    prepare_ligand,
    prepare_ligand_states,
    smiles_seed,
)


ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"
PROPYLAMINE_SMILES = "CCCN"
BENZENE_SMILES = "c1ccccc1"


class TestIonizationAndTautomers:
    def test_aspirin_deprotonates_at_ph_74(self):
        states = enumerate_ligand_states(ASPIRIN_SMILES, ph=7.4, max_states=1)
        assert len(states) == 1
        mol = Chem.MolFromSmiles(states[0])
        assert mol is not None
        assert Chem.GetFormalCharge(mol) == -1

    def test_aliphatic_amine_protonates_at_ph_74(self):
        states = enumerate_ligand_states(PROPYLAMINE_SMILES, ph=7.4, max_states=1)
        assert len(states) == 1
        mol = Chem.MolFromSmiles(states[0])
        assert mol is not None
        assert Chem.GetFormalCharge(mol) == 1

    def test_neutral_hydrocarbon_unchanged_at_ph_74(self):
        states = enumerate_ligand_states(BENZENE_SMILES, ph=7.4, max_states=1)
        assert len(states) == 1
        mol = Chem.MolFromSmiles(states[0])
        assert mol is not None
        assert Chem.GetFormalCharge(mol) == 0

    def test_unactivated_catechols_and_resorcinols_stay_protonated_at_ph_74(self):
        # Dopamine (catechol pKa ~9.0/10.6, amine pKa ~8.9) -> +1 cation at pH 7.4
        dopamine_states = enumerate_ligand_states("NCCc1ccc(O)c(O)c1", ph=7.4, max_states=1)
        dop_mol = Chem.MolFromSmiles(dopamine_states[0])
        assert dop_mol is not None
        assert Chem.GetFormalCharge(dop_mol) == 1
        assert "[O-]" not in dopamine_states[0]

        # Luminespib (HSP90 resorcinol inhibitor, resorcinol pKa ~9.4) -> neutral phenols
        lum_smi = "CCNC(=O)C1=NOC(=C1C2=CC=C(C=C2)CN3CCOCC3)C4=CC(=C(C=C4O)O)C(C)C"
        lum_states = enumerate_ligand_states(lum_smi, ph=7.4, max_states=1)
        lum_mol = Chem.MolFromSmiles(lum_states[0])
        assert lum_mol is not None
        assert "[O-]" not in lum_states[0]
        assert Chem.GetFormalCharge(lum_mol) in (0, 1)

        # Activated 4-nitrophenol (pKa 7.15) stays deprotonated at pH 7.4
        np_states = enumerate_ligand_states("Oc1ccc([N+](=O)[O-])cc1", ph=7.4, max_states=1)
        np_mol = Chem.MolFromSmiles(np_states[0])
        assert np_mol is not None
        assert Chem.GetFormalCharge(np_mol) == -1

    def test_preserve_pose_skips_ionization(self):
        mol = Chem.AddHs(Chem.MolFromSmiles(ASPIRIN_SMILES))
        from rdkit.Chem import AllChem

        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        AllChem.EmbedMolecule(mol, params)
        sdf = Chem.MolToMolBlock(mol)

        states, err = prepare_ligand_states(
            sdf_content=sdf, ph=7.4, ionize=True, preserve_pose=True
        )
        assert err is None
        assert len(states) == 1
        assert states[0]["formal_charge"] == 0

        ionized_states, err2 = prepare_ligand_states(
            sdf_content=sdf, ph=7.4, ionize=True, preserve_pose=False
        )
        assert err2 is None
        assert len(ionized_states) == 1
        assert ionized_states[0]["formal_charge"] == -1


class TestDeterministicSeeding:
    def test_smiles_seed_is_deterministic_and_canonical(self):
        s1 = smiles_seed("OCCc1ccccc1", base_seed=42)
        s2 = smiles_seed("c1ccccc1CCO", base_seed=42)
        assert s1 == s2
        assert s1 > 0

    def test_prepare_ligand_same_seed_gives_identical_pdbqt(self):
        pdbqt1, n1, r1, err1 = prepare_ligand(smiles="CC(=O)Oc1ccccc1C(=O)O", seed=42)
        pdbqt2, n2, r2, err2 = prepare_ligand(smiles="CC(=O)Oc1ccccc1C(=O)O", seed=42)
        assert err1 is None and err2 is None
        assert n1 == n2 and r1 == r2
        assert pdbqt1 == pdbqt2


class TestParserAndModels:
    def test_parse_vina_output_preserves_meeko_smiles_and_splits_flex_and_waters(self):
        sample_out = (
            "MODEL 1\n"
            "REMARK VINA RESULT:    -8.4      0.000      0.000\n"
            "REMARK SMILES CCO\n"
            "REMARK SMILES IDX 1 2 3\n"
            "REMARK H PARENT 3 4\n"
            "ROOT\n"
            "ATOM      1  C1  UNL     1       1.000   2.000   3.000  1.00  0.00    +0.000 C \n"
            "ATOM      2  O1  UNL     1       2.000   2.000   3.000  1.00  0.00    -0.300 OA\n"
            "ATOM      3  W   UNL     1       3.500   2.000   3.000  1.00  0.00    +0.000 W \n"
            "ENDROOT\n"
            "TORSDOF 0\n"
            "BEGIN_RES TYR A 242\n"
            "ROOT\n"
            "ATOM      1  CB  TYR A 242       5.000   5.000   5.000  1.00  0.00    +0.000 C \n"
            "ATOM      2  OH  TYR A 242       4.000   2.000   3.000  1.00  0.00    -0.300 OA\n"
            "ENDROOT\n"
            "END_RES TYR A 242\n"
            "ENDMDL\n"
        )
        poses = parse_vina_output(sample_out)
        assert len(poses) == 1
        pose = poses[0]
        assert "REMARK SMILES CCO" in pose.pdbqt
        assert "REMARK SMILES IDX 1 2 3" in pose.pdbqt
        assert "REMARK H PARENT 3 4" in pose.pdbqt
        assert "BEGIN_RES" not in pose.pdbqt
        assert pose.flex_pdbqt is not None
        assert "BEGIN_RES TYR A 242" in pose.flex_pdbqt
        assert "END_RES TYR A 242" in pose.flex_pdbqt
        assert len(pose.retained_waters) == 1
        assert pose.retained_waters[0]["x"] == 3.5

        # Constraints evaluate moved flex side chain and ignore W pseudo-atoms:
        # rigid receptor had TYR 242 OH far away at (20,20,20), flex moved it to (4,2,3) -> 2.0 A from O1!
        rigid_receptor = (
            "ATOM      1  OH  TYR A 242      20.000  20.000  20.000  1.00  0.00    -0.300 OA\n"
        )
        c = Constraint(residue_number=242, atom_names=("OH",), chain="A", max_distance=3.5)
        from app.constraints import parse_atoms

        ev = evaluate(pose.pdbqt, parse_atoms(rigid_receptor), [c], flex_pdbqt=pose.flex_pdbqt)
        assert ev.satisfied is True
        dist = next(iter(ev.distances.values()))
        # O1 is at (2,2,3), moved OH is at (4,2,3) -> 2.0 A (NOT 0.5 A from W at (3.5,2,3)!)
        assert abs(dist - 2.0) < 0.05

    def test_pose_to_sdf_strips_water_pseudo_atoms_without_tungsten(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        from rdkit.Chem import AllChem

        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        AllChem.EmbedMolecule(mol, params)
        template_sdf = Chem.MolToMolBlock(mol)
        pdbqt, _n, _r, err = prepare_ligand(sdf_content=template_sdf, hydrate=True)
        assert err is None and pdbqt is not None
        assert " W" in pdbqt

        rebuilt_sdf = pose_to_sdf(pdbqt, template_sdf)
        assert rebuilt_sdf is not None
        rebuilt = Chem.MolFromMolBlock(rebuilt_sdf, removeHs=False)
        assert rebuilt is not None
        elements = {a.GetSymbol() for a in rebuilt.GetAtoms()}
        assert "W" not in elements
        assert elements == {"C", "O", "H"}

    def test_request_models_accept_search_preset_and_smiles_library(self):
        req = DockAutoRequest(
            receptor_pdb="ATOM\n",
            ligand_sdf="MOL\n",
            center_x=0,
            center_y=0,
            center_z=0,
            search_preset="detail",
            seed=7,
            scoring="ad4",
            hydrate=True,
            flex_residues=["A/TYR242"],
        )
        assert req.search_preset == "detail"
        assert req.seed == 7
        assert req.hydrate is True

        lib_req = DockLibraryRequest(
            receptor_pdb="ATOM\n",
            ligands=[{"name": "cmp1", "smiles": "CCO"}],
            center_x=0,
            center_y=0,
            center_z=0,
        )
        assert lib_req.ligands[0].smiles == "CCO"
        assert lib_req.ligands[0].sdf is None
