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

"""Tests for putting a candidate pose in a reference's frame.

The superposition itself has a ground truth available, which is rare enough to
be worth exploiting: apply a known rigid transform to a structure and a correct
Kabsch must undo it exactly. Several tests do that rather than assert a
plausible-looking RMSD.

The rest pin the judgment calls. That a reflection is rejected -- an SVD on a
near-degenerate pocket will happily return one, and it superposes the points
beautifully while inverting the structure's chirality. That too few matched
residues is an error rather than a confident fit on three points. That a bad
superposition says so, since every displacement measured in a bad frame inherits
the error.
"""

import math

import numpy as np
import pytest

from app.align import (
    CLOSE_ENOUGH_A,
    MIN_POCKET_RESIDUES,
    SUSPECT_RMSD_A,
    AlignmentError,
    align,
    kabsch,
    parse_pdb,
)

# A pocket of CA atoms wrapped around a ligand. Twenty residues, which is over
# the matching floor, spread in three dimensions so the superposition is not
# degenerate -- a ring of points in one plane has a reflection that fits as well
# as the rotation does.
def _receptor(count: int = 20) -> list[str]:
    lines = []
    for index in range(count):
        angle = 2 * math.pi * index / count
        radius = 6.0 + (index % 3)
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        z = -4.0 + 0.8 * (index % 5)
        lines.append(
            f"ATOM  {index + 1:>5}  CA  ALA A{index + 1:>4}    "
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00           C"
        )
    return lines


def _ligand(
    points: list[tuple[float, float, float]],
    serial: int = 500,
    residue: str = "LIG",
    chain: str = "L",
    element: str = "C",
) -> list[str]:
    lines = []
    for index, (x, y, z) in enumerate(points):
        lines.append(
            f"HETATM{serial + index:>5}  {element}{index + 1:<2} "
            f"{residue:>3} {chain:1}   1    "
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00           {element:>2}"
        )
    return lines


LIGAND_POINTS = [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (0.0, 1.5, 0.0), (0.0, 0.0, 1.5)]


def complex_pdb(ligand_points=None, receptor_residues: int = 20) -> str:
    points = LIGAND_POINTS if ligand_points is None else ligand_points
    return "\n".join(_receptor(receptor_residues) + _ligand(points)) + "\nEND\n"


def transformed(text: str, rotation: np.ndarray, translation: np.ndarray) -> str:
    """Apply a rigid transform to every coordinate, leaving the columns alone."""
    out = []
    for line in text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) > 54:
            point = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
            moved = point @ rotation.T + translation
            out.append(line[:30] + "%8.3f%8.3f%8.3f" % tuple(moved) + line[54:])
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def rotation_about_z(radians: float) -> np.ndarray:
    cos, sin = math.cos(radians), math.sin(radians)
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


class TestKabsch:
    def test_recovers_a_known_rotation(self):
        target = np.random.default_rng(0).normal(size=(30, 3))
        expected = rotation_about_z(0.6)
        rotation, translation = kabsch(target @ expected.T, target)
        assert np.allclose(rotation, expected.T, atol=1e-9)
        assert np.allclose(translation, 0.0, atol=1e-9)

    def test_recovers_a_known_translation(self):
        target = np.random.default_rng(1).normal(size=(30, 3))
        shift = np.array([11.0, -4.0, 7.5])
        rotation, translation = kabsch(target + shift, target)
        assert np.allclose(rotation, np.eye(3), atol=1e-9)
        assert np.allclose(translation, -shift, atol=1e-9)

    def test_never_returns_a_reflection(self):
        # A proper rotation has determinant +1. An SVD on a near-degenerate
        # covariance will return -1 given the chance, which superposes the
        # points perfectly and mirrors the structure -- turning every stereo
        # centre into its enantiomer while the RMSD reports a flawless fit.
        rng = np.random.default_rng(2)
        for _ in range(20):
            flat = rng.normal(size=(12, 3))
            flat[:, 2] = 0.0  # coplanar: the degenerate case
            rotation, _translation = kabsch(flat, flat * np.array([1.0, 1.0, -1.0]))
            assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-9)


class TestParsing:
    def test_reads_coordinates_from_the_fixed_columns(self):
        atoms = parse_pdb(complex_pdb())
        assert len(atoms) == 24
        ligand = [atom for atom in atoms if atom.record == "HETATM"]
        assert len(ligand) == 4
        assert ligand[1].point == (1.5, 0.0, 0.0)

    def test_skips_alternate_conformations_past_the_first(self):
        # A residue modelled in two positions has two real positions; the mean
        # of them is a place no atom occupies.
        base = complex_pdb().splitlines()
        alt = base[0][:16] + "B" + base[0][17:]
        atoms = parse_pdb("\n".join(base + [alt]))
        assert len(atoms) == 24

    def test_a_round_trip_through_the_writer_preserves_coordinates(self):
        # The columns are the format: a shifted chain ID or a misplaced atom
        # name is how a carbon silently becomes a calcium.
        atoms = parse_pdb(complex_pdb())
        rewritten = parse_pdb(
            "\n".join(atom.to_pdb_line(index + 1) for index, atom in enumerate(atoms))
        )
        assert len(rewritten) == len(atoms)
        for before, after in zip(atoms, rewritten):
            assert before.point == after.point
            assert before.element == after.element
            assert before.chain == after.chain
            assert before.residue_name == after.residue_name
            assert before.residue_number == after.residue_number


class TestSuperposition:
    def test_undoes_a_known_transform_exactly(self):
        reference = complex_pdb()
        candidate = transformed(
            reference, rotation_about_z(0.7), np.array([13.0, -7.0, 21.0])
        )
        result = align(reference, candidate)
        assert result.rmsd == pytest.approx(0.0, abs=1e-3)
        assert result.centroid_shift == pytest.approx(0.0, abs=1e-2)
        assert result.matched_residues == 20

    def test_a_displaced_ligand_stays_displaced(self):
        # The receptors superpose; the ligand is genuinely somewhere else and
        # must not be fitted onto the reference's.
        reference = complex_pdb()
        moved_ligand = [(x + 3.0, y, z) for x, y, z in LIGAND_POINTS]
        result = align(reference, complex_pdb(moved_ligand))
        assert result.rmsd == pytest.approx(0.0, abs=1e-3)
        assert result.centroid_shift == pytest.approx(3.0, abs=1e-2)

    def test_too_few_shared_residues_is_an_error(self):
        # Three points fix a rigid body exactly, so a fit on them has zero
        # residual and no evidence it is right.
        reference = complex_pdb(receptor_residues=MIN_POCKET_RESIDUES - 1)
        with pytest.raises(AlignmentError, match="too few"):
            align(reference, reference)

    def test_mismatched_numbering_is_named_as_the_cause(self):
        reference = complex_pdb()
        renumbered = "\n".join(
            line[:22] + f"{int(line[22:26]) + 900:>4}" + line[26:]
            if line.startswith("ATOM  ")
            else line
            for line in reference.splitlines()
        )
        with pytest.raises(AlignmentError, match="numbering"):
            align(reference, renumbered)

    def test_a_poor_superposition_warns(self):
        # Every displacement is measured in the fitted frame, so a frame that
        # did not converge has to say so rather than report confident numbers.
        rng = np.random.default_rng(3)
        reference = complex_pdb()
        scattered = []
        for line in reference.splitlines():
            if line.startswith("ATOM  "):
                point = (
                    np.array(
                        [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                    )
                    + rng.normal(scale=4.0, size=3)
                )
                scattered.append(line[:30] + "%8.3f%8.3f%8.3f" % tuple(point) + line[54:])
            else:
                scattered.append(line)
        result = align(reference, "\n".join(scattered) + "\n")
        assert result.rmsd > SUSPECT_RMSD_A
        assert any("RMSD" in warning for warning in result.warnings)

    def test_a_structure_with_no_ligand_is_an_error(self):
        with pytest.raises(AlignmentError, match="no ligand"):
            align(complex_pdb(), "\n".join(_receptor()) + "\nEND\n")

    def test_an_empty_structure_is_an_error(self):
        with pytest.raises(AlignmentError, match="no atom records"):
            align(complex_pdb(), "REMARK nothing here\nEND\n")


class TestOverlay:
    def test_puts_the_two_ligands_on_reserved_chains(self):
        result = align(complex_pdb(), complex_pdb())
        chains = {
            line[21]
            for line in result.overlay_pdb.splitlines()
            if line.startswith(("ATOM", "HETATM"))
        }
        assert chains == {"A", "R", "L"}

    def test_the_candidate_ligand_is_written_in_the_reference_frame(self):
        reference = complex_pdb()
        candidate = transformed(
            reference, rotation_about_z(1.1), np.array([40.0, 5.0, -12.0])
        )
        result = align(reference, candidate)
        placed = [
            atom
            for atom in parse_pdb(result.overlay_pdb)
            if atom.chain == "L"
        ]
        assert [atom.point for atom in placed] == [
            pytest.approx(point, abs=1e-2) for point in LIGAND_POINTS
        ]

    def test_serials_do_not_collide(self):
        result = align(complex_pdb(), complex_pdb())
        serials = [
            atom.serial
            for atom in parse_pdb(result.overlay_pdb)
        ]
        assert len(serials) == len(set(serials))


class TestDisplacements:
    def test_an_exactly_reproduced_contact_reads_as_reached(self):
        result = align(
            complex_pdb(),
            complex_pdb(),
            contact_points={"A:5:hbond": list(LIGAND_POINTS[1])},
        )
        assert result.displacements[0].distance == 0.0
        assert result.displacements[0].verdict == "reached"
        assert result.displacements[0].nearest_element == "C"

    def test_a_contact_in_another_subpocket_reads_as_far(self):
        result = align(
            complex_pdb(),
            complex_pdb(),
            contact_points={"A:5:hbond": [9.0, 9.0, 9.0]},
        )
        assert result.displacements[0].verdict == "far"

    def test_the_measurement_is_taken_after_the_transform(self):
        # The whole point: a candidate in its own frame is nowhere near the
        # reference's contact points until it has been moved into theirs.
        reference = complex_pdb()
        candidate = transformed(
            reference, rotation_about_z(2.0), np.array([-30.0, 18.0, 6.0])
        )
        result = align(
            reference, candidate, contact_points={"A:5:hbond": list(LIGAND_POINTS[2])}
        )
        assert result.displacements[0].distance == pytest.approx(0.0, abs=1e-2)

    def test_the_threshold_admits_a_perfect_reproduction(self):
        # Calibrated against the floor rather than from PLIP's cutoffs: a
        # contact point is a centroid over the interactions sharing one coarse
        # key, so a molecule aligned against itself does not score zero. Over
        # the 422 contacts in the 52 type-3 references the 99th percentile of
        # that floor is 2.08 A, so a tighter bar would call a perfect
        # reproduction a miss.
        assert CLOSE_ENOUGH_A >= 2.0

    def test_points_are_sorted_and_echoed_back(self):
        result = align(
            complex_pdb(),
            complex_pdb(),
            contact_points={
                "A:9:hydrophobic": list(LIGAND_POINTS[0]),
                "A:5:hbond": list(LIGAND_POINTS[1]),
            },
        )
        assert [d.key for d in result.displacements] == [
            "A:5:hbond",
            "A:9:hydrophobic",
        ]
        assert result.displacements[0].reference_point == list(LIGAND_POINTS[1])

    def test_no_contact_points_means_no_displacements(self):
        assert align(complex_pdb(), complex_pdb()).displacements == []

    def test_the_counts_split_the_three_verdicts(self):
        payload = align(
            complex_pdb(),
            complex_pdb(),
            contact_points={
                # On the atom at (0, 0, 0).
                "A:1:hbond": list(LIGAND_POINTS[0]),
                # 3.0 A from the nearest atom, which is the one at (1.5, 0, 0).
                "A:2:hbond": [4.5, 0.0, 0.0],
                "A:3:hbond": [20.0, 20.0, 20.0],
            },
        ).to_dict()
        assert (payload["num_reached"], payload["num_near"], payload["num_far"]) == (
            1,
            1,
            1,
        )


class TestLigandDesignation:
    def test_honours_a_requested_residue_name(self):
        text = (
            "\n".join(
                _receptor()
                + _ligand(LIGAND_POINTS)
                + _ligand([(2.0, 2.0, 2.0)], serial=600, residue="NAG", chain="B")
            )
            + "\nEND\n"
        )
        result = align(text, text, reference_ligand="NAG", candidate_ligand="NAG")
        assert result.reference_ligand.startswith("NAG")

    def test_a_missing_designation_lists_what_is_present(self):
        with pytest.raises(AlignmentError, match="LIG"):
            align(complex_pdb(), complex_pdb(), reference_ligand="ZZZ")

    def test_water_is_never_the_ligand(self):
        text = (
            "\n".join(
                _receptor()
                + _ligand(LIGAND_POINTS)
                + [
                    f"HETATM  {700 + i:>3}  O   HOH W{i:>4}    "
                    f"{i:>8.3f}   0.000   0.000  1.00  0.00           O"
                    for i in range(40)
                ]
            )
            + "\nEND\n"
        )
        assert align(text, text).reference_ligand.startswith("LIG")
