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

"""Tests for screening molecules against a 3D pharmacophore.

The model under test is built by hand from a known molecule's own features, so
"this molecule matches" has a right answer: the molecule the model was made from
has to match it, and a molecule missing one of its families has to not.

The Pharao tests skip rather than fail when the optional dependency is absent,
because the whole point of the seam is that the image works without it.
"""

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from app.pharmacophore import perceive
from app.pharmacophore_screen import (
    DEFAULT_ENGINE,
    MAX_MOLECULES,
    available_engines,
    screen,
)

# Two aromatic rings, an amide donor and an ether acceptor: enough families that
# a model over it has something to miss.
REFERENCE = "CNC(=O)Cc1ccccc1OCc1ccncc1"
# Same two rings, no donor and no amide.
NO_DONOR = "c1ccccc1OCc1ccncc1"
# Nothing in common.
ALKANE = "CCCCCCCC"

HAS_PHARAO = "pharao" in available_engines()


def model_from(smiles: str, tolerance: float = 2.0, required: int = 3) -> dict:
    """A pharmacophore built from one molecule's own posed features."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=0xBEEF) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    report, error = perceive(Chem.MolToMolBlock(Chem.RemoveHs(mol)))
    assert error is None

    features, seen = [], set()
    for entry in report["features"]:
        if entry["family"] in seen:
            continue
        seen.add(entry["family"])
        features.append({
            "index": len(features),
            "family": entry["family"],
            "position": entry["position"],
            "normal": entry["normal"],
            "tolerance_a": tolerance,
            "fraction": 1.0,
            "residues": [],
        })
    return {
        "features": features[:4],
        "excluded_volumes": [],
        "min_required_features": required,
    }


def test_the_rdkit_engine_is_always_available():
    assert "rdkit" in available_engines()
    assert DEFAULT_ENGINE == "rdkit"


def test_the_molecule_a_model_was_built_from_matches_it():
    report, error = screen(model_from(REFERENCE), [
        {"name": "reference", "smiles": REFERENCE}
    ])

    assert error is None
    assert report["results"][0]["passes"] is True


def test_a_molecule_missing_a_family_cannot_match_it():
    report, error = screen(model_from(REFERENCE), [
        {"name": "no_donor", "smiles": NO_DONOR}
    ])

    assert error is None
    row = report["results"][0]
    assert row["num_matched"] < row["num_features"]


def test_an_unrelated_molecule_is_not_a_hit():
    report, error = screen(model_from(REFERENCE), [
        {"name": "alkane", "smiles": ALKANE}
    ])

    assert error is None
    assert report["results"][0]["passes"] is False


def test_results_are_ranked_and_hits_counted():
    report, error = screen(model_from(REFERENCE), [
        {"name": "alkane", "smiles": ALKANE},
        {"name": "reference", "smiles": REFERENCE},
        {"name": "no_donor", "smiles": NO_DONOR},
    ])

    assert error is None
    assert report["screened"] == 3
    fits = [row["fit"] for row in report["results"]]
    assert fits == sorted(fits, reverse=True), "best fit first"
    assert report["results"][0]["name"] == "reference"


def test_an_unparseable_molecule_is_recorded_not_raised():
    report, error = screen(model_from(REFERENCE), [
        {"name": "junk", "smiles": "not a molecule"},
        {"name": "reference", "smiles": REFERENCE},
    ])

    assert error is None
    assert report["screened"] == 1
    assert report["failures"][0]["name"] == "junk"


def test_a_model_with_one_feature_is_refused():
    thin = model_from(REFERENCE)
    thin["features"] = thin["features"][:1]

    report, error = screen(thin, [{"name": "reference", "smiles": REFERENCE}])

    assert report is None
    assert "at least two features" in error


def test_an_unknown_engine_is_refused_by_name():
    report, error = screen(
        model_from(REFERENCE), [{"name": "r", "smiles": REFERENCE}], engine="glide"
    )

    assert report is None
    assert "glide" in error


def test_no_molecules_is_refused():
    report, error = screen(model_from(REFERENCE), [])

    assert report is None
    assert "No molecules" in error


def test_too_many_molecules_is_refused():
    report, error = screen(
        model_from(REFERENCE),
        [{"name": f"m{i}", "smiles": "CCO"} for i in range(MAX_MOLECULES + 1)],
    )

    assert report is None
    assert str(MAX_MOLECULES) in error


def test_an_sdf_molecule_is_accepted():
    mol = Chem.AddHs(Chem.MolFromSmiles(REFERENCE))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    block = Chem.MolToMolBlock(Chem.RemoveHs(mol))

    report, error = screen(model_from(REFERENCE), [{"name": "ref", "sdf": block}])

    assert error is None
    assert report["screened"] == 1


@pytest.mark.skipif(not HAS_PHARAO, reason="PyPharao is not installed in this image")
def test_the_pharao_engine_scores_a_continuous_tanimoto():
    """The reason the engine exists: a graded score rather than a count."""
    report, error = screen(
        model_from(REFERENCE),
        [{"name": "reference", "smiles": REFERENCE}],
        engine="pharao",
    )

    assert error is None
    row = report["results"][0]
    assert report["engine"] == "pharao"
    assert 0.0 < row["tanimoto"] <= 1.0


@pytest.mark.skipif(not HAS_PHARAO, reason="PyPharao is not installed in this image")
def test_pharao_ranks_the_reference_above_an_alkane():
    report, error = screen(
        model_from(REFERENCE),
        [{"name": "alkane", "smiles": ALKANE},
         {"name": "reference", "smiles": REFERENCE}],
        engine="pharao",
    )

    assert error is None
    names = [row["name"] for row in report["results"]]
    assert names[0] == "reference"


@pytest.mark.skipif(HAS_PHARAO, reason="PyPharao is installed in this image")
def test_asking_for_a_missing_engine_says_so_rather_than_failing():
    report, error = screen(
        model_from(REFERENCE), [{"name": "r", "smiles": REFERENCE}], engine="pharao"
    )

    assert report is None
    assert "not installed" in error


def test_rdkit_screen_rejects_heavy_atom_clash_with_excluded_volume():
    model = model_from(REFERENCE, tolerance=2.0, required=3)
    # Place an exclusion sphere right on top of one of the reference's own
    # heavy atoms so every aligned conformer of REFERENCE must clash with it.
    mol = Chem.AddHs(Chem.MolFromSmiles(REFERENCE))
    assert AllChem.EmbedMolecule(mol, randomSeed=0xBEEF) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    ref_sdf = Chem.MolToMolBlock(Chem.RemoveHs(mol))
    report_feat, _ = perceive(ref_sdf)
    centroid = report_feat["heavy_atom_positions"][0]
    model["excluded_volumes"] = [
        {"kind": "receptor", "position": centroid, "radius_a": 2.5}
    ]
    # Add exclusion spheres around every feature centroid's neighborhood as well
    # to guarantee no conformer orientation avoids the wall.
    for pos in report_feat["heavy_atom_positions"][:5]:
        model["excluded_volumes"].append(
            {"kind": "receptor", "position": pos, "radius_a": 2.0}
        )

    report, error = screen(
        model,
        [{"name": "ref_clash", "sdf": ref_sdf}],
        engine="rdkit",
        num_conformers=5,
    )
    assert error is None
    row = report["results"][0]
    assert row["clashes"] > 0
    assert row["passes"] is False


def test_screen_response_preserves_dropped_features_via_endpoint():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    model = model_from(REFERENCE)
    # Append a hydrophobic feature so pharao drops it and we verify Pydantic
    # preserves `dropped_features` instead of stripping it.
    model["features"].append({
        "index": len(model["features"]),
        "family": "hydrophobic",
        "position": [0.0, 0.0, 0.0],
        "normal": None,
        "tolerance_a": 1.5,
        "fraction": 1.0,
        "residues": [],
    })
    engine = "pharao" if HAS_PHARAO else "rdkit"
    resp = client.post(
        "/pharmacophore-screen",
        json={
            "model": model,
            "molecules": [{"name": "ref", "smiles": REFERENCE}],
            "engine": engine,
            "num_conformers": 10,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert "dropped_features" in body
    assert body["num_conformers"] == 10
    if HAS_PHARAO:
        assert any(d["family"] == "hydrophobic" for d in body["dropped_features"])
