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

"""Selecting a pose by a required contact rather than by score alone.

The case this exists for, measured on the BET bromodomains: docking four
domain-selective probes back into their own crystal structures found a
near-native pose every time and ranked it 9th, 10th and 17th, while putting
a pose 8 to 10 A away at the top. Sampling was right, ranking was wrong, so
the fix belongs in selection.

The two failure modes worth testing are the quiet ones. A constraint naming
a residue the receptor does not have must raise rather than pass every pose,
and ``best_affinity`` must follow the pose that is actually returned first --
a score taken from one pose and coordinates from another is a mismatch
nothing downstream could detect.
"""

import pytest
from app.constraints import (
    Constraint,
    ConstraintTargetMissing,
    apply,
    evaluate,
    measure,
    parse_atoms,
)
from app.models import DockingPose

# Asn140 of a bromodomain, the acetyl-lysine anchor, at the origin.
RECEPTOR = "\n".join(
    [
        "ATOM      1  CA  ASN A 140       0.000   0.000   0.000  1.00  0.00     0.000 C ",
        "ATOM      2  ND2 ASN A 140       1.000   0.000   0.000  1.00  0.00     0.000 N ",
        "ATOM      3  OD1 ASN A 140       2.000   0.000   0.000  1.00  0.00     0.000 OA",
        "ATOM      4  CA  LEU A  92      20.000   0.000   0.000  1.00  0.00     0.000 C ",
    ]
)


def pose(name: str, element: str, x: float) -> str:
    return (
        f"ATOM      1  {name:<3} UNL Z   1    "
        f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00     0.000 {element}"
    )


def docking_pose(rank: int, affinity: float, pdbqt: str) -> DockingPose:
    return DockingPose(rank=rank, affinity=affinity, pdbqt=pdbqt)


ANCHOR = Constraint(
    residue_number=140, atom_names=("ND2",), residue_name="ASN", max_distance=3.5
)


class TestReadingCoordinates:
    def test_atoms_are_parsed_by_column_not_by_whitespace(self):
        """PDBQT packs charge and AutoDock type onto the end of the line, and
        adjacent coordinates can run together; splitting on whitespace gets
        the wrong atom without failing."""
        atoms = parse_atoms(RECEPTOR)
        assert [a.name for a in atoms] == ["CA", "ND2", "OD1", "CA"]
        assert atoms[1].residue_name == "ASN"
        assert atoms[1].residue_number == 140
        assert atoms[1].chain == "A"
        assert atoms[1].x == pytest.approx(1.0)

    def test_the_autodock_type_is_read_as_the_element(self):
        assert parse_atoms(RECEPTOR)[2].element == "OA"

    def test_non_atom_records_are_ignored(self):
        assert parse_atoms("REMARK VINA RESULT: -9.1\nTORSDOF 3\n") == []


class TestMeasuringOneContact:
    def test_distance_is_the_closest_approach(self):
        atoms = parse_atoms(pose("N1", "N", 3.0))
        assert measure(atoms, parse_atoms(RECEPTOR), ANCHOR) == pytest.approx(2.0)

    def test_hydrogens_never_count(self):
        """A PDBQT from a united-atom preparation has no non-polar hydrogens,
        so counting them would make the contact depend on the preparation."""
        atoms = parse_atoms(pose("HD1", "HD", 1.5))
        assert measure(atoms, parse_atoms(RECEPTOR), ANCHOR) is None

    def test_a_ligand_with_no_eligible_atom_measures_none(self):
        atoms = parse_atoms(pose("C1", "C", 1.5))
        assert measure(atoms, parse_atoms(RECEPTOR), ANCHOR) is None

    def test_an_empty_element_list_accepts_any_heavy_atom(self):
        anywhere = Constraint(residue_number=140, atom_names=("ND2",), ligand_elements=())
        atoms = parse_atoms(pose("C1", "C", 1.5))
        assert measure(atoms, parse_atoms(RECEPTOR), anywhere) == pytest.approx(0.5)

    def test_a_missing_receptor_atom_raises_rather_than_passing(self):
        """The dangerous outcome. A constraint on a residue this structure
        does not have is a mistake in the request, and quietly satisfying it
        would mark every pose as anchored."""
        absent = Constraint(residue_number=433, atom_names=("ND2",))
        with pytest.raises(ConstraintTargetMissing, match="433"):
            measure(parse_atoms(pose("N1", "N", 1.5)), parse_atoms(RECEPTOR), absent)

    def test_the_residue_name_is_checked_when_given(self):
        wrong = Constraint(residue_number=140, residue_name="HIS")
        with pytest.raises(ConstraintTargetMissing):
            measure(parse_atoms(pose("N1", "N", 1.5)), parse_atoms(RECEPTOR), wrong)

    def test_the_chain_is_checked_when_given(self):
        other = Constraint(residue_number=140, atom_names=("ND2",), chain="B")
        with pytest.raises(ConstraintTargetMissing):
            measure(parse_atoms(pose("N1", "N", 1.5)), parse_atoms(RECEPTOR), other)


class TestEvaluatingAPose:
    def test_a_contact_inside_the_cutoff_satisfies(self):
        result = evaluate(pose("N1", "N", 3.0), parse_atoms(RECEPTOR), [ANCHOR])
        assert result.satisfied
        assert list(result.distances.values()) == [2.0]

    def test_a_contact_outside_the_cutoff_does_not(self):
        result = evaluate(pose("N1", "N", 10.0), parse_atoms(RECEPTOR), [ANCHOR])
        assert not result.satisfied

    def test_every_constraint_must_hold(self):
        second = Constraint(
            residue_number=92, atom_names=("CA",), max_distance=2.0, label="Leu92"
        )
        result = evaluate(pose("N1", "N", 3.0), parse_atoms(RECEPTOR), [ANCHOR, second])
        assert not result.satisfied
        assert result.distances["Leu92"] == pytest.approx(17.0)


class TestRankingPoses:
    def make(self):
        # Affinity order is the opposite of constraint order, which is the
        # situation that motivated this: the best-scoring pose is the one
        # that is not anchored.
        return [
            docking_pose(1, -10.5, pose("N1", "N", 12.0)),
            docking_pose(2, -9.0, pose("N1", "N", 9.0)),
            docking_pose(3, -8.2, pose("N1", "N", 2.5)),
        ]

    def test_rank_promotes_the_satisfying_pose(self):
        ranked = apply(self.make(), RECEPTOR, [ANCHOR], mode="rank")
        assert ranked[0].affinity == pytest.approx(-8.2)
        assert ranked[0].satisfies_constraints is True
        assert [p.rank for p in ranked] == [1, 2, 3]

    def test_nothing_is_discarded(self):
        """A run where no pose is anchored is a result. An empty list would
        be indistinguishable from a docking failure."""
        ranked = apply(self.make(), RECEPTOR, [ANCHOR], mode="rank")
        assert len(ranked) == 3
        assert sum(1 for p in ranked if not p.satisfies_constraints) == 2

    def test_report_annotates_without_reordering(self):
        reported = apply(self.make(), RECEPTOR, [ANCHOR], mode="report")
        assert reported[0].affinity == pytest.approx(-10.5)
        assert reported[0].satisfies_constraints is False
        assert reported[2].satisfies_constraints is True

    def test_affinity_order_is_kept_within_each_group(self):
        poses = [
            docking_pose(1, -10.5, pose("N1", "N", 12.0)),
            docking_pose(2, -9.0, pose("N1", "N", 2.0)),
            docking_pose(3, -8.2, pose("N1", "N", 2.5)),
        ]
        ranked = apply(poses, RECEPTOR, [ANCHOR], mode="rank")
        assert [p.affinity for p in ranked] == pytest.approx([-9.0, -8.2, -10.5])

    def test_no_constraints_leaves_everything_alone(self):
        untouched = apply(self.make(), RECEPTOR, [], mode="rank")
        assert [p.affinity for p in untouched] == pytest.approx([-10.5, -9.0, -8.2])
        assert all(p.satisfies_constraints is None for p in untouched)
