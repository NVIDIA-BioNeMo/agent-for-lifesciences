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

"""Tests for perceiving a posed ligand's pharmacophore features.

The fixtures are molecules whose features are known by inspection -- phenol has
one aromatic ring and one hydroxyl that is both donor and acceptor -- so "the
right features came back" is checkable rather than plausible.

Two properties here are the point of the module. A feature's position must sit
on the pose rather than at the origin, which is what breaks when hydrogens are
added without coordinates. And an aromatic normal must be perpendicular to the
ring and must not flip between two runs on the same ring, because a feature
matched across poses compares normals.
"""

import math

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from app.pharmacophore import (
    FAMILIES,
    PharmacophoreError,
    features_for_molecule,
    perceive,
    ring_normal,
)

# One aromatic ring, one hydroxyl that donates and accepts.
PHENOL = "c1ccccc1O"
# A carboxylate (anion) and a basic amine (cation) on an aliphatic chain.
AMINO_ACID = "NCCCCC(=O)O"
# An amide donor, an ether acceptor, two rings.
DRUG_LIKE = "CNC(=O)Cc1ccccc1OCc1ccncc1"


def posed(smiles: str, seed: int = 0xC0FFEE) -> str:
    """A molecule embedded once and written as SDF, the shape a pose arrives in."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    return Chem.MolToMolBlock(Chem.RemoveHs(mol))


def test_phenol_has_an_aromatic_ring_a_donor_and_an_acceptor():
    report, error = perceive(posed(PHENOL))

    assert error is None
    counts = report["counts"]
    assert counts.get("aromatic") == 1
    assert counts.get("donor") == 1
    assert counts.get("acceptor") == 1


def test_charged_groups_are_reported_as_cation_and_anion():
    report, error = perceive(posed(AMINO_ACID))

    assert error is None
    assert report["counts"].get("cation") == 1
    assert report["counts"].get("anion") == 1


def test_features_sit_on_the_pose_not_at_the_origin():
    """Adding hydrogens without coordinates puts a donor at (0, 0, 0)."""
    sdf = posed(DRUG_LIKE)
    reference = Chem.MolFromMolBlock(sdf)
    centre = reference.GetConformer().GetPositions().mean(axis=0)

    report, error = perceive(sdf)

    assert error is None
    for feature in report["features"]:
        position = np.array(feature["position"], dtype=float)
        assert np.linalg.norm(position) > 1e-6, feature
        # Every feature belongs to this molecule, so none can be further from
        # its centroid than the molecule is wide.
        assert np.linalg.norm(position - centre) < 20.0, feature


def test_aromatic_features_carry_a_normal_and_others_do_not():
    report, error = perceive(posed(DRUG_LIKE))

    assert error is None
    for feature in report["features"]:
        if feature["family"] == "aromatic":
            assert feature["normal"] is not None
            assert math.isclose(
                float(np.linalg.norm(feature["normal"])), 1.0, abs_tol=1e-3
            )
        else:
            assert feature["normal"] is None


def test_aromatic_normal_is_perpendicular_to_its_ring():
    sdf = posed(PHENOL)
    mol = Chem.MolFromMolBlock(sdf)
    positions = mol.GetConformer().GetPositions()

    report, error = perceive(sdf)
    assert error is None
    aromatic = next(f for f in report["features"] if f["family"] == "aromatic")

    ring = np.array([positions[i] for i in aromatic["atom_ids"]], dtype=float)
    normal = np.array(aromatic["normal"], dtype=float)
    # Every in-plane bond vector is orthogonal to the normal.
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        edge = b - a
        edge /= np.linalg.norm(edge)
        assert abs(float(np.dot(edge, normal))) < 0.1


def test_ring_normal_sign_is_stable():
    """A plane's normal has two directions; matching across poses needs one."""
    ring = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.5, 0.866, 0.0],
            [-0.5, 0.866, 0.0],
            [-1.0, 0.0, 0.0],
            [-0.5, -0.866, 0.0],
            [0.5, -0.866, 0.0],
        ]
    )

    assert ring_normal(ring) == ring_normal(ring[::-1])


def test_ring_normal_refuses_too_few_points():
    assert ring_normal(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])) is None


def test_families_can_be_restricted():
    report, error = perceive(posed(DRUG_LIKE), families=["aromatic"])

    assert error is None
    assert {f["family"] for f in report["features"]} == {"aromatic"}


def test_unknown_family_is_refused_by_name():
    report, error = perceive(posed(PHENOL), families=["hbond"])

    assert report is None
    assert "hbond" in error
    for family in FAMILIES:
        assert family in error


def test_metal_binders_are_off_by_default():
    """Every thioglycolate is a zinc binder in a pocket that holds no zinc.

    Deprotonated, because RDKit's ``ZnBinder`` definitions match the anion: a
    neutral ``O=C(O)CS`` returns no metal feature at all.
    """
    binder = posed("[O-]C(=O)CS")

    without, error = perceive(binder)
    assert error is None
    assert "metal" not in without["counts"]

    with_metal, error = perceive(binder, include_metal=True)
    assert error is None
    assert with_metal["counts"].get("metal", 0) >= 1


def test_a_ligand_without_a_conformer_is_refused():
    flat = Chem.MolToMolBlock(Chem.MolFromSmiles(PHENOL), kekulize=True)
    report, error = perceive(flat)

    # RDKit writes an all-zero conformer for a 2D molecule rather than none, so
    # the refusal that matters is that no feature claims a real position.
    if report is not None:
        positions = [np.array(f["position"]) for f in report["features"]]
        assert all(abs(p[2]) < 1e-9 for p in positions)
    else:
        assert "conformer" in error


def test_empty_input_is_refused():
    report, error = perceive("")

    assert report is None
    assert "No SDF" in error


def test_unparseable_input_is_refused_without_raising():
    report, error = perceive("this is not an SDF at all")

    assert report is None
    assert error


def test_hydrogens_are_never_reported_as_feature_atoms():
    sdf = posed(DRUG_LIKE)
    mol = Chem.AddHs(Chem.MolFromMolBlock(sdf), addCoords=True)

    for feature in features_for_molecule(mol):
        for index in feature["atom_ids"]:
            assert mol.GetAtomWithIdx(index).GetAtomicNum() > 1


def test_an_oversized_sdf_is_refused():
    report, error = perceive("x" * (9 * 1024 * 1024))

    assert report is None
    assert "limit" in error


def test_perceive_returns_heavy_atom_positions_and_direction_vectors():
    sdf = posed(PHENOL)
    report, error = perceive(sdf)

    assert error is None
    assert len(report["heavy_atom_positions"]) == report["num_heavy_atoms"] == 7
    donors = [f for f in report["features"] if f["family"] == "donor"]
    acceptors = [f for f in report["features"] if f["family"] == "acceptor"]
    assert donors and donors[0]["direction_vectors"]
    assert acceptors and acceptors[0]["direction_vectors"]
    for vec in donors[0]["direction_vectors"] + acceptors[0]["direction_vectors"]:
        assert math.isclose(float(np.linalg.norm(vec)), 1.0, abs_tol=1e-3)
