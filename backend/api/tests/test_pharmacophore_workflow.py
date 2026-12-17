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

"""Tests for building a pharmacophore from docked poses.

The fixtures are synthetic receptors and hand-placed features, because the
properties under test are geometric and a real docking run would make them
approximate. A pocket is a short alanine helix with known CA coordinates, so a
frame fingerprint is checkable; features are placed at named points, so
"clustered into one" and "25 A apart" are facts rather than estimates.

The assertion that matters most is the last group. Comparing two models built in
different crystals without superposing them returned a confident Jaccard of
0.714 over points 25 A apart during the proof of concept, and `compare` exists
to make that impossible rather than merely unlikely.
"""

import numpy as np
import pytest

from api.graph.workflows import pharmacophore as P
from api.graph.workflows.pharmacophore import (
    FeatureCluster,
    PharmacophoreError,
    PoseFeatures,
)


def receptor(offset=(0.0, 0.0, 0.0), residues: int = 24, chain: str = "A"):
    """A short poly-alanine run with CA atoms on a line, as a Biopython model.

    Built in memory rather than parsed so the coordinates are exactly known.
    """
    from Bio.PDB.Atom import Atom
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Model import Model
    from Bio.PDB.Residue import Residue

    model = Model(0)
    ch = Chain(chain)
    shift = np.asarray(offset, dtype=float)
    for i in range(residues):
        residue = Residue((" ", 200 + i, " "), "ALA", "")
        base = np.array([float(i) * 1.5, 0.0, 0.0]) + shift
        for name, delta in (
            ("N", [0.0, 0.0, 0.0]),
            ("CA", [0.5, 0.0, 0.0]),
            ("C", [1.0, 0.0, 0.0]),
            ("O", [1.0, 1.0, 0.0]),
            ("CB", [0.5, 1.4, 0.0]),
        ):
            coord = (base + np.asarray(delta, dtype=float)).astype("f")
            residue.add(Atom(name, coord, 10.0, 1.0, " ", name, i * 10 + 1,
                             element=name[0]))
        ch.add(residue)
    model.add(ch)
    return model


def water(model, label_number: int, position, chain: str = "S"):
    """Add one HOH to ``model`` and return its label."""
    from Bio.PDB.Atom import Atom
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Residue import Residue

    if chain not in [c.id for c in model]:
        model.add(Chain(chain))
    residue = Residue(("W", label_number, " "), "HOH", "")
    residue.add(Atom("O", np.asarray(position, dtype="f"), 10.0, 1.0, " ", "O",
                     label_number, element="O"))
    model[chain].add(residue)
    return f"{chain}/HOH{label_number}"


def pose(compound: str, *features, contacts=None, partners=None) -> PoseFeatures:
    """One pose from ``compound``, its features given as (family, position)."""
    return PoseFeatures(
        compound=compound,
        label=f"{compound}-pose",
        features=[
            {"family": family, "type": family, "atom_ids": [n],
             "position": list(position), "normal": None}
            for n, (family, position) in enumerate(features)
        ],
        contact_points=contacts or {},
        partner_points=partners or {},
    )


# --------------------------------------------------------------- clustering


def test_the_same_feature_across_poses_becomes_one():
    poses = [
        pose("a", ("donor", (5.0, 2.0, 0.0))),
        pose("b", ("donor", (5.3, 2.1, 0.0))),
        pose("c", ("donor", (5.1, 1.9, 0.2))),
    ]

    clusters = P.cluster_features(poses)

    assert len(clusters) == 1
    assert clusters[0].support == 3


def test_features_of_different_families_never_merge():
    """A donor and a hydrophobe in one place are two requirements, not one."""
    poses = [
        pose("a", ("donor", (5.0, 2.0, 0.0))),
        pose("b", ("hydrophobic", (5.0, 2.0, 0.0))),
    ]

    clusters = P.cluster_features(poses)

    assert len(clusters) == 2
    assert {c.family for c in clusters} == {"donor", "hydrophobic"}


def test_distant_features_stay_separate():
    poses = [
        pose("a", ("donor", (5.0, 2.0, 0.0))),
        pose("b", ("donor", (12.0, 2.0, 0.0))),
    ]

    assert len(P.cluster_features(poses)) == 2


def test_support_counts_compounds_not_poses():
    """A floppy compound with many poses must not outvote the rest."""
    poses = [
        pose("floppy", ("donor", (5.0, 2.0, 0.0))),
        pose("floppy", ("donor", (5.1, 2.0, 0.0))),
        pose("floppy", ("donor", (5.2, 2.0, 0.0))),
        pose("floppy", ("donor", (4.9, 2.0, 0.0))),
        pose("rigid", ("donor", (5.0, 2.1, 0.0))),
    ]

    clusters = P.cluster_features(poses)

    assert len(clusters) == 1
    assert clusters[0].support == 2, "four poses of one compound are one vote"


# ------------------------------------------------------------------- build


def model_from(poses, **kwargs):
    rec = kwargs.pop("model", None) or receptor()
    return P.build(poses, rec, "A", np.array([10.0, 3.0, 0.0]),
                   receptor_ref="pdb_test", **kwargs)


def test_a_feature_below_support_is_left_out():
    poses = [
        pose("a", ("donor", (5.0, 2.0, 0.0))),
        pose("b", ("donor", (5.1, 2.0, 0.0))),
        pose("c", ("acceptor", (20.0, 2.0, 0.0))),
    ]

    built = model_from(poses, min_support=0.5)

    assert [f["family"] for f in built["features"]] == ["donor"]
    assert built["below_support"] == 1


def test_the_model_is_reduced_and_says_what_it_dropped():
    poses = [
        pose("a", *[("hydrophobic", (float(i) * 4.0, 2.0, 0.0)) for i in range(10)]),
        pose("b", *[("hydrophobic", (float(i) * 4.0, 2.1, 0.0)) for i in range(10)]),
    ]

    built = model_from(poses, max_features=4)

    assert len(built["features"]) == 4
    assert len(built["dropped"]) == 6
    assert all("max_features" in d["reason"] for d in built["dropped"])


def test_tolerance_is_clamped_into_the_accepted_band():
    assert P.tolerance_for(0.1) == P.MIN_TOLERANCE_A
    assert P.tolerance_for(5.0) == P.MAX_TOLERANCE_A
    assert P.tolerance_for(1.5) == 1.5
    # A caller asking for a radius tighter than docking's own noise is refused
    # the same way.
    assert P.tolerance_for(1.5, fixed=0.2) == P.MIN_TOLERANCE_A


def test_a_donor_gets_its_direction_from_the_receptor_partner():
    """The projected point sits on the atom the bond reaches, not on a guess."""
    poses = [
        pose("a", ("donor", (5.0, 2.0, 0.0)),
             contacts={"A:201:hbond": [5.0, 2.0, 0.0]},
             partners={"A:201:hbond": [5.0, 4.6, 0.0]}),
        pose("b", ("donor", (5.1, 2.0, 0.0)),
             contacts={"A:201:hbond": [5.1, 2.0, 0.0]},
             partners={"A:201:hbond": [5.0, 4.6, 0.0]}),
    ]

    built = model_from(poses)
    donor = built["features"][0]

    assert donor["projected_point"] == pytest.approx([5.0, 4.6, 0.0], abs=0.01)


def test_a_donor_with_no_partner_records_no_direction():
    poses = [
        pose("a", ("donor", (5.0, 2.0, 0.0))),
        pose("b", ("donor", (5.1, 2.0, 0.0))),
    ]

    assert model_from(poses)["features"][0]["projected_point"] is None


def test_features_name_the_residues_they_sit_against():
    poses = [
        pose("a", ("donor", (3.5, 1.4, 0.0))),
        pose("b", ("donor", (3.6, 1.4, 0.0))),
    ]

    built = model_from(poses)

    assert built["features"][0]["residues"], "a feature on the helix names a residue"


def test_anisotropy_distinguishes_a_banana_from_a_ball():
    tight = FeatureCluster(family="hydrophobic", position=np.zeros(3))
    for i in range(6):
        tight.members[f"c{i}"] = [np.array([0.1 * (i - 3), 0.0, 0.0])]
    tight.refresh()

    assert tight.anisotropy() is not None
    spreads = tight.anisotropy()
    # All the variance on one axis: a line, not a sphere.
    assert spreads[0] > 0.05
    assert spreads[1] < 1e-6


# -------------------------------------------------------------- the waters


def test_a_water_no_pose_touches_becomes_an_excluded_volume():
    rec = receptor()
    label = water(rec, 53, (10.0, 6.0, 0.0))
    poses = [
        pose("a", ("donor", (10.0, 2.0, 0.0))),
        pose("b", ("donor", (10.1, 2.0, 0.0))),
    ]

    built = P.build(poses, rec, "A", np.array([10.0, 3.0, 0.0]),
                    keep_waters=[label])

    assert built["waters"][0]["displaced"] is False
    assert any(v["kind"] == "water" for v in built["excluded_volumes"])


def test_a_displaced_water_is_not_an_excluded_volume():
    """Being displaceable is the interesting thing about a water."""
    rec = receptor()
    label = water(rec, 53, (10.0, 2.0, 0.0))
    poses = [
        pose("a", ("donor", (10.0, 2.0, 0.0))),
        pose("b", ("donor", (10.1, 2.0, 0.0))),
    ]

    built = P.build(poses, rec, "A", np.array([10.0, 3.0, 0.0]),
                    keep_waters=[label])

    assert built["waters"][0]["displaced"] is True
    assert not any(v["kind"] == "water" for v in built["excluded_volumes"])


def test_exclusions_can_be_turned_off():
    poses = [pose("a", ("donor", (5.0, 2.0, 0.0))),
             pose("b", ("donor", (5.1, 2.0, 0.0)))]

    assert model_from(poses, with_exclusions=False)["excluded_volumes"] == []


def test_receptor_atoms_near_a_feature_become_exclusions():
    poses = [pose("a", ("donor", (5.0, 2.0, 0.0))),
             pose("b", ("donor", (5.1, 2.0, 0.0)))]

    built = model_from(poses)

    assert any(v["kind"] == "receptor" for v in built["excluded_volumes"])


# -------------------------------------------------------------- the frame


def test_the_same_receptor_gives_the_same_fingerprint():
    centre = np.array([10.0, 3.0, 0.0])

    assert P.frame_fingerprint(receptor(), "A", centre) == P.frame_fingerprint(
        receptor(), "A", centre
    )


def test_a_shifted_receptor_gives_a_different_fingerprint():
    centre = np.array([10.0, 3.0, 0.0])

    assert P.frame_fingerprint(receptor(), "A", centre) != P.frame_fingerprint(
        receptor(offset=(25.0, 0.0, 0.0)), "A", centre + np.array([25.0, 0.0, 0.0])
    )


def test_a_frame_with_no_nearby_backbone_is_refused():
    with pytest.raises(PharmacophoreError, match="no frame"):
        P.frame_fingerprint(receptor(), "A", np.array([500.0, 0.0, 0.0]))


# ------------------------------------------------------------- comparison


def two_models(gap: float = 25.0):
    """One pharmacophore built twice, the second in a receptor ``gap`` away.

    Same pocket, same features, different crystal frame: the exact situation
    that produced a confident answer about nothing.
    """
    shift = np.array([gap, 0.0, 0.0])
    target = P.build(
        [pose("a", ("donor", (10.0, 2.0, 0.0)), ("aromatic", (13.0, 2.0, 0.0))),
         pose("b", ("donor", (10.1, 2.0, 0.0)), ("aromatic", (13.1, 2.0, 0.0)))],
        receptor(), "A", np.array([11.0, 2.0, 0.0]), receptor_ref="target",
    )
    counter = P.build(
        [pose("a", ("donor", tuple(np.array([10.0, 2.0, 0.0]) + shift)),
              ("aromatic", tuple(np.array([13.0, 2.0, 0.0]) + shift))),
         pose("b", ("donor", tuple(np.array([10.1, 2.0, 0.0]) + shift)),
              ("aromatic", tuple(np.array([13.1, 2.0, 0.0]) + shift)))],
        receptor(offset=tuple(shift)), "A", np.array([11.0, 2.0, 0.0]) + shift,
        receptor_ref="counter",
    )
    return target, counter


def test_comparing_across_frames_without_receptors_is_refused():
    target, counter = two_models()

    with pytest.raises(PharmacophoreError, match="different receptor frames"):
        P.compare(target, counter)


def test_comparing_across_frames_superposes_and_then_agrees():
    """The proof of concept's 25 A error, now impossible."""
    target, counter = two_models(gap=25.0)

    result = P.compare(
        target, counter,
        target_model=receptor(), counter_model=receptor(offset=(25.0, 0.0, 0.0)),
        target_chain="A", counter_chain="A",
    )

    assert result["fit"]["superposed"] is True
    assert result["fit"]["rms_a"] < 0.1
    # Superposed, the two models are the same model.
    assert len(result["shared"]) == 2
    assert result["mean_shared_gap_a"] < 0.5


def test_models_in_one_frame_compare_without_superposing():
    poses_t = [pose("a", ("donor", (10.0, 2.0, 0.0))),
               pose("b", ("donor", (10.1, 2.0, 0.0)))]
    poses_c = [pose("a", ("donor", (10.0, 2.0, 0.0))),
               pose("b", ("donor", (10.1, 2.0, 0.0)))]
    rec = receptor()
    centre = np.array([10.0, 2.0, 0.0])
    target = P.build(poses_t, rec, "A", centre)
    counter = P.build(poses_c, rec, "A", centre)

    result = P.compare(target, counter)

    assert result["fit"]["same_frame"] is True
    assert result["fit"]["superposed"] is False
    assert len(result["shared"]) == 1


def test_a_counter_only_feature_becomes_an_exclusion():
    """Negative design: miss the off-target by not feeding what it wants."""
    rec = receptor()
    centre = np.array([10.0, 2.0, 0.0])
    target = P.build(
        [pose("a", ("donor", (10.0, 2.0, 0.0))),
         pose("b", ("donor", (10.1, 2.0, 0.0)))],
        rec, "A", centre,
    )
    counter = P.build(
        [pose("a", ("donor", (10.0, 2.0, 0.0)), ("anion", (16.0, 2.0, 0.0))),
         pose("b", ("donor", (10.1, 2.0, 0.0)), ("anion", (16.1, 2.0, 0.0)))],
        rec, "A", centre,
    )

    result = P.compare(target, counter)

    assert len(result["counter_only"]) == 1
    assert result["counter_only"][0]["family"] == "anion"
    assert len(result["selectivity"]["excluded_volumes"]) == 1


def test_compare_reports_the_spread_ratio_of_a_shared_feature():
    """A pocket that holds a shared feature more tightly is a narrower pocket."""
    rec = receptor()
    centre = np.array([10.0, 2.0, 0.0])
    tight = P.build(
        [pose("a", ("hydrophobic", (10.00, 2.00, 0.0))),
         pose("b", ("hydrophobic", (10.12, 2.00, 0.0))),
         pose("c", ("hydrophobic", (9.90, 2.08, 0.0))),
         pose("d", ("hydrophobic", (10.05, 1.94, 0.1)))],
        rec, "A", centre,
    )
    loose = P.build(
        [pose("a", ("hydrophobic", (10.0, 2.0, 0.0))),
         pose("b", ("hydrophobic", (10.9, 2.0, 0.0))),
         pose("c", ("hydrophobic", (9.2, 2.3, 0.0))),
         pose("d", ("hydrophobic", (10.4, 1.3, 0.4)))],
        rec, "A", centre,
    )

    result = P.compare(tight, loose)

    assert len(result["shared"]) == 1
    assert result["shared"][0]["spread_ratio"] is not None


# ------------------------------------------------------------- validation


def test_build_refuses_no_poses():
    with pytest.raises(PharmacophoreError, match="nothing to model"):
        P.build([], receptor(), "A", np.zeros(3))


@pytest.mark.parametrize("support", [0.0, -0.5, 1.5])
def test_build_refuses_an_impossible_support(support):
    poses = [pose("a", ("donor", (5.0, 2.0, 0.0)))]

    with pytest.raises(PharmacophoreError, match="min_support"):
        P.build(poses, receptor(), "A", np.zeros(3), min_support=support)


def test_build_refuses_zero_features():
    poses = [pose("a", ("donor", (5.0, 2.0, 0.0)))]

    with pytest.raises(PharmacophoreError, match="max_features"):
        P.build(poses, receptor(), "A", np.zeros(3), max_features=0)


# ---------------------------------------------------------------- scoring


def test_a_pose_presenting_every_feature_passes():
    poses = [pose("a", ("donor", (10.0, 2.0, 0.0)), ("aromatic", (13.0, 2.0, 0.0))),
             pose("b", ("donor", (10.1, 2.0, 0.0)), ("aromatic", (13.1, 2.0, 0.0)))]
    built = model_from(poses, with_exclusions=False, min_required_features=2)

    result = P.score_pose(built, [
        {"family": "donor", "position": [10.0, 2.0, 0.0]},
        {"family": "aromatic", "position": [13.0, 2.0, 0.0]},
    ])

    assert result["num_matched"] == 2
    assert result["fit"] == 1.0
    assert result["passes"] is True


def test_a_pose_missing_a_feature_reports_which():
    poses = [pose("a", ("donor", (10.0, 2.0, 0.0)), ("aromatic", (13.0, 2.0, 0.0))),
             pose("b", ("donor", (10.1, 2.0, 0.0)), ("aromatic", (13.1, 2.0, 0.0)))]
    built = model_from(poses, with_exclusions=False)

    result = P.score_pose(built, [{"family": "donor", "position": [10.0, 2.0, 0.0]}])

    assert result["num_matched"] == 1
    assert [m["family"] for m in result["missed"]] == ["aromatic"]


def test_a_pose_on_an_excluded_volume_fails_however_well_it_matches():
    rec = receptor()
    label = water(rec, 53, (10.0, 6.0, 0.0))
    poses = [pose("a", ("donor", (10.0, 2.0, 0.0))),
             pose("b", ("donor", (10.1, 2.0, 0.0)))]
    built = P.build(poses, rec, "A", np.array([10.0, 3.0, 0.0]),
                    keep_waters=[label], min_required_features=1)

    result = P.score_pose(built, [
        {"family": "donor", "position": [10.0, 2.0, 0.0]},
        # Sitting on the undisplaced water.
        {"family": "hydrophobic", "position": [10.0, 6.0, 0.0]},
    ])

    assert result["num_matched"] >= 1
    assert result["clashes"] >= 1
    assert result["passes"] is False


def test_one_ligand_feature_cannot_satisfy_two_model_features():
    poses = [pose("a", ("donor", (10.0, 2.0, 0.0)), ("donor", (11.8, 2.0, 0.0))),
             pose("b", ("donor", (10.1, 2.0, 0.0)), ("donor", (11.9, 2.0, 0.0)))]
    built = model_from(poses, with_exclusions=False)
    assert len(built["features"]) == 2

    result = P.score_pose(built, [{"family": "donor", "position": [10.9, 2.0, 0.0]}])

    assert result["num_matched"] <= 1


# ----------------------------------------------------------------- export


def test_pml_export_writes_every_feature_and_volume():
    rec = receptor()
    label = water(rec, 53, (10.0, 6.0, 0.0))
    poses = [
        pose("a", ("donor", (10.0, 2.0, 0.0)), ("aromatic", (13.0, 2.0, 0.0)),
             contacts={"A:201:hbond": [10.0, 2.0, 0.0]},
             partners={"A:201:hbond": [10.0, 4.5, 0.0]}),
        pose("b", ("donor", (10.1, 2.0, 0.0)), ("aromatic", (13.1, 2.0, 0.0)),
             contacts={"A:201:hbond": [10.1, 2.0, 0.0]},
             partners={"A:201:hbond": [10.0, 4.5, 0.0]}),
    ]
    built = P.build(poses, rec, "A", np.array([11.0, 2.0, 0.0]), keep_waters=[label])

    xml = P.to_pml(built, name="pgk2")

    assert "pharmacophore" in xml and 'name="pgk2"' in xml
    # The donor has a partner, so it is written as a vector rather than a point.
    assert "<vector" in xml
    assert "exclusion" in xml


def test_pml_is_well_formed_xml():
    from xml.etree.ElementTree import fromstring

    poses = [pose("a", ("hydrophobic", (10.0, 2.0, 0.0))),
             pose("b", ("hydrophobic", (10.1, 2.0, 0.0)))]
    built = model_from(poses)

    root = fromstring(P.to_pml(built))

    assert root.tag == "pharmacophore"
    assert len(list(root)) >= 1


# ------------------------------------------------- family balance


def test_one_family_cannot_monopolise_the_model():
    """The fix for a model of seven hydrophobics.

    RDKit emits a hydrophobic feature per aromatic carbon, so hydrophobics are
    the most numerous and the most frequently shared by construction. Ranking
    purely by support on the real DEL library returned seven hydrophobics and
    nothing else -- a model that says "be greasy here" and cannot tell two
    paralogs apart. Here the hydrophobics also have the highest support, and
    the polar features still have to get in.
    """
    compounds = [f"c{i}" for i in range(10)]
    poses = []
    for n, cid in enumerate(compounds):
        spec = [("hydrophobic", (10.0 + 2.0 * k, 2.0, 0.0)) for k in range(6)]
        # Polar features on fewer compounds, so support alone would exclude them.
        if n < 6:
            spec.append(("donor", (10.0, 5.0, 0.0)))
            spec.append(("acceptor", (14.0, 5.0, 0.0)))
        poses.append(pose(cid, *spec))

    built = P.build(poses, receptor(), "A", np.array([12.0, 3.0, 0.0]),
                    min_support=0.5, max_features=4, with_exclusions=False)

    families = {f["family"] for f in built["features"]}
    assert "hydrophobic" in families
    assert families & {"donor", "acceptor"}, "a polar feature must survive"
    assert len(families) >= 2


def test_a_model_of_one_family_says_so():
    """A four-hydrophobic model was once presented as a success. It cannot
    discriminate, and the report now says why rather than leaving the reader
    to notice the family column is all one value.
    """
    from api.tools.pharmacophore_tools import describe_model

    poses = [
        pose(f"c{i}", *[("hydrophobic", (10.0 + 2.0 * k, 2.0, 0.0)) for k in range(4)])
        for i in range(6)
    ]
    built = P.build(poses, receptor(), "A", np.array([12.0, 3.0, 0.0]),
                    min_support=0.5, max_features=4, with_exclusions=False)
    assert {f["family"] for f in built["features"]} == {"hydrophobic"}

    text = describe_model(built)

    assert "Every feature of this model is hydrophobic" in text
    assert "per aromatic carbon" in text, "and why that happens"
    assert "no directional content" in text


def test_a_model_the_compounds_barely_agree_on_says_so():
    from api.tools.pharmacophore_tools import describe_model

    built = {
        "poses": 61,
        "compounds": [f"c{i}" for i in range(61)],
        "frame": {"receptor_ref": "pdb_x", "chain": "A"},
        "features": [
            {"index": 0, "family": "hydrophobic", "support": 24, "of": 61,
             "tolerance_a": 1.0, "spread_a": 0.85, "residues": ["LEU257"],
             "projected_point": None, "normal": None},
        ],
        "dropped": [],
        "below_support": 571,
        "thresholds": {"min_support": 0.3},
    }

    text = describe_model(built)

    assert "571 candidate feature(s) fell below" in text
    assert "agree on almost nothing" in text


def test_max_per_family_caps_a_family_explicitly():
    poses = [
        pose(f"c{i}", *[("hydrophobic", (10.0 + 2.0 * k, 2.0, 0.0)) for k in range(6)])
        for i in range(6)
    ]

    built = P.build(poses, receptor(), "A", np.array([12.0, 3.0, 0.0]),
                    min_support=0.5, max_features=6, max_per_family=2,
                    with_exclusions=False)

    assert len(built["features"]) == 2


def test_the_strongest_family_still_leads_the_table():
    poses = [
        pose(f"c{i}", ("hydrophobic", (10.0, 2.0, 0.0)),
             *( [("donor", (14.0, 2.0, 0.0))] if i < 4 else [] ))
        for i in range(8)
    ]

    built = P.build(poses, receptor(), "A", np.array([12.0, 3.0, 0.0]),
                    min_support=0.4, max_features=4, with_exclusions=False)

    assert built["features"][0]["family"] == "hydrophobic"
    assert built["features"][0]["support"] >= built["features"][-1]["support"]


# ---------------------------------------- resolution, and headers that lie


REMARK_3_PDB = """\
REMARK   3   RESOLUTION RANGE HIGH (ANGSTROMS) : 1.44
REMARK   3   RESOLUTION RANGE LOW  (ANGSTROMS) : 32.13
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00  0.00           N
ATOM      2  CA  ALA A   1      11.400  10.000  10.000  1.00  0.00           C
END
"""

REMARK_2_PDB = """\
REMARK   2 RESOLUTION. 9.90 ANGSTROMS.
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00  0.00           N
ATOM      2  CA  ALA A   1      11.400  10.000  10.000  1.00  0.00           C
END
"""

BOTH_PDB = """\
REMARK   2 RESOLUTION. 9.90 ANGSTROMS.
REMARK   3   RESOLUTION RANGE HIGH (ANGSTROMS) : 1.44
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00  0.00           N
ATOM      2  CA  ALA A   1      11.400  10.000  10.000  1.00  0.00           C
END
"""


def test_a_refinement_resolution_is_read_when_remark_2_is_absent():
    """Biopython reads only REMARK 2; refined depositions state it in REMARK 3.

    Both CACHE #7 co-crystals do, at 1.44 and 1.45 A, and without this they
    arrived as "resolution unknown" and escaped the guard entirely.
    """
    from api.graph.workflows.crystal_waters import _resolution
    from api.graph.workflows.pocket import parse_structure

    assert _resolution(parse_structure(REMARK_3_PDB, "r3")) == 1.44


def test_remark_2_still_wins_when_it_is_present():
    """A fallback, not an override: REMARK 2 is where the format says to look."""
    from api.graph.workflows.crystal_waters import _resolution
    from api.graph.workflows.pocket import parse_structure

    assert _resolution(parse_structure(REMARK_2_PDB, "r2")) == 9.9
    assert _resolution(parse_structure(BOTH_PDB, "both")) == 9.9


def test_a_structure_with_no_resolution_at_all_reports_none():
    from api.graph.workflows.crystal_waters import _resolution
    from api.graph.workflows.pocket import parse_structure

    bare = "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00  C\nEND\n"
    assert _resolution(parse_structure(bare, "bare")) is None


def test_a_header_its_own_waters_contradict_is_named():
    """CACHE #7's cmp21 states 9.90 A while modelling 609 ordered waters."""
    from api.graph.workflows.crystal_waters import _contradicts_its_waters

    said = _contradicts_its_waters(9.90, 5, "cmp21/A")

    assert "9.90" in said and "5" in said
    assert "not resolvable" in said


@pytest.mark.parametrize(
    "resolution,waters",
    [(1.44, 5), (None, 5), (9.90, 0), (3.0, 5)],
)
def test_nothing_is_said_when_there_is_no_contradiction(resolution, waters):
    """A fine structure, an unknown one, or a coarse one modelling no water."""
    from api.graph.workflows.crystal_waters import _contradicts_its_waters

    assert _contradicts_its_waters(resolution, waters, "x") == ""


def test_the_contradiction_reaches_the_caller_when_the_run_fails():
    """The failure path raises, so a warning only in the report would be lost.

    This is the case that cost the time: four chains of one file excluded on a
    header nobody would think to doubt, and an error that pointed at the
    comparison instead.
    """
    from api.graph.workflows import crystal_waters as C
    from api.graph.workflows.pocket import parse_structure

    def as_text(remark: str) -> str:
        lines = [remark]
        serial = 1
        for i in range(24):
            base = np.array([float(i) * 1.5, 0.0, 0.0])
            for atom, delta, element in (
                ("N", [0.0, 0.0, 0.0], "N"), ("CA", [0.5, 0.0, 0.0], "C"),
                ("C", [1.0, 0.0, 0.0], "C"), ("O", [1.0, 1.0, 0.0], "O"),
                ("CB", [0.5, 1.4, 0.0], "C"),
            ):
                x, y, z = base + np.asarray(delta)
                lines.append(
                    f"ATOM  {serial:5d}  {atom:<3} ALA A{200 + i:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 10.00          {element:>2}"
                )
                serial += 1
        lines.append(
            "HETATM  900  O   HOH S   1      10.000   2.000   0.000  "
            "1.00 10.00           O"
        )
        lines.append("END")
        return "\n".join(lines) + "\n"

    good = parse_structure(
        as_text("REMARK   3   RESOLUTION RANGE HIGH (ANGSTROMS) : 1.40"), "good")
    liar = parse_structure(as_text("REMARK   2 RESOLUTION. 9.90 ANGSTROMS."), "liar")

    specs = [
        C.StructureSpec(label="good", chain="A", pocket_residues=[205, 206, 207]),
        C.StructureSpec(label="liar", chain="A", pocket_residues=[205, 206, 207]),
    ]
    with pytest.raises(C.CrystalWatersError) as caught:
        C.consensus_waters([good, liar], specs, reference=0, max_resolution_a=3.5)

    assert "not resolvable" in str(caught.value)
    assert C.CONTRADICTION_ADVICE in str(caught.value)


# ----------------------------------------- all-atom exclusions & H-bond vectors


def test_score_pose_rejects_heavy_atom_clash_even_when_features_clear():
    rec = receptor()
    label = water(rec, 53, (10.0, 6.0, 0.0))
    poses = [
        pose("a", ("donor", (10.0, 2.0, 0.0))),
        pose("b", ("donor", (10.1, 2.0, 0.0))),
    ]
    built = P.build(
        poses, rec, "A", np.array([10.0, 3.0, 0.0]),
        keep_waters=[label], min_required_features=1,
    )
    # Keep only the water exclusion at (10, 6, 0) so the donor at (10, 2, 0)
    # sits well clear of it.
    built["excluded_volumes"] = [
        v for v in built["excluded_volumes"] if v["kind"] == "water"
    ]
    assert len(built["excluded_volumes"]) == 1

    # The only perceived feature sits cleanly at (10, 2, 0), far from the
    # excluded volume at (10, 6, 0). Without heavy_atoms it passes, whereas
    # passing heavy_atoms catches a non-feature substituent at 0.0 A.
    features = [{"family": "donor", "position": [10.0, 2.0, 0.0]}]
    legacy = P.score_pose(built, features)
    assert legacy["passes"] is True
    assert legacy["clashes"] == 0

    strict = P.score_pose(
        built,
        features,
        heavy_atoms=[[10.0, 2.0, 0.0], [10.0, 6.0, 0.0]],
    )
    assert strict["clashes"] == 1
    assert strict["passes"] is False


def test_water_status_uses_heavy_atoms_when_supplied():
    rec = receptor()
    label = water(rec, 53, (10.0, 6.0, 0.0))
    # Feature is far away at (10, 2, 0), but a heavy atom sits right on the water.
    p = P.PoseFeatures(
        compound="a",
        label="a",
        features=[{"family": "donor", "position": [10.0, 2.0, 0.0]}],
        heavy_atoms=[[10.0, 2.0, 0.0], [10.0, 6.2, 0.0]],
    )
    rows = P.water_status(rec, [label], [p])
    assert len(rows) == 1
    assert rows[0]["displaced"] is True
    assert rows[0]["nearest_atom_a"] <= 0.5


def test_score_pose_enforces_hbond_direction_and_aromatic_normal():
    model = {
        "features": [
            {
                "index": 0,
                "family": "donor",
                "position": [0.0, 0.0, 0.0],
                "tolerance_a": 1.5,
                "fraction": 1.0,
                "projected_point": [0.0, 3.0, 0.0],
                "normal": None,
                "residues": ["GLU10"],
            },
            {
                "index": 1,
                "family": "aromatic",
                "position": [4.0, 0.0, 0.0],
                "tolerance_a": 1.5,
                "fraction": 1.0,
                "projected_point": None,
                "normal": [0.0, 0.0, 1.0],
                "residues": ["PHE20"],
            },
        ],
        "excluded_volumes": [],
        "min_required_features": 2,
    }
    good = P.score_pose(
        model,
        [
            {"family": "donor", "position": [0.0, 0.0, 0.0], "direction_vectors": [[0.0, 1.0, 0.0]]},
            {"family": "aromatic", "position": [4.0, 0.0, 0.0], "normal": [0.0, 0.0, -1.0]},
        ],
        heavy_atoms=[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
    )
    assert good["passes"] is True
    assert good["num_matched"] == 2
    assert good["direction_mismatches"] == []

    # Flipped donor (180 deg away) and perpendicular ring normal (90 deg) must fail.
    bad = P.score_pose(
        model,
        [
            {"family": "donor", "position": [0.0, 0.0, 0.0], "direction_vectors": [[0.0, -1.0, 0.0]]},
            {"family": "aromatic", "position": [4.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]},
        ],
        heavy_atoms=[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
    )
    assert bad["passes"] is False
    assert bad["num_matched"] == 0
    assert len(bad["direction_mismatches"]) == 2
