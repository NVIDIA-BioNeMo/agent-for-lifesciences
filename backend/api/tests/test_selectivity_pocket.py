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

"""Locating one pocket in two structures, and refusing when it is two pockets.

The defect these guard against is silent by construction: a box centred on the
wrong residue still docks, still scores, and still produces a selectivity
number. So the assertions here are mostly about what the module *refuses* to
do.

Structures are built atom by atom rather than downloaded, so the suite stays
offline and a failure names the geometry rather than the PDB's weather.
"""

import pytest
from api.graph.workflows.pocket import (
    MIN_CORRESPONDENCE,
    LiningResidue,
    PocketError,
    compare_linings,
    ligand_center,
    parse_structure,
    pocket_lining,
    residue_center,
)


def atom(serial, name, resname, chain, resnum, xyz, hetero=False):
    record = "HETATM" if hetero else "ATOM  "
    x, y, z = xyz
    element = name[0]
    return (
        f"{record}{serial:>5} {name:<4} {resname:>3} {chain}{resnum:>4}    "
        f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00          {element:>2}"
    )


def protein_shell(resnames, chain="A", first=100, radius=5.0, center=(0.0, 0.0, 0.0)):
    """One CA per residue, on a ring at ``radius`` around ``center``."""
    import math

    lines = []
    count = len(resnames)
    for index, resname in enumerate(resnames):
        angle = 2 * math.pi * index / count
        lines.append(
            atom(
                index + 1,
                "CA",
                resname,
                chain,
                first + index,
                (
                    center[0] + radius * math.cos(angle),
                    center[1] + radius * math.sin(angle),
                    center[2],
                ),
            )
        )
    return lines


def adenine(chain="A", resnum=900, center=(0.0, 0.0, 0.0), resname="ATP"):
    """Enough purine atoms to be recognised as an adenine, around ``center``."""
    names = ["N1", "C2", "N3", "C4", "C5", "C6", "N6", "N7", "C8", "N9"]
    lines = []
    for index, name in enumerate(names):
        offset = (index - len(names) / 2) * 0.1
        lines.append(
            atom(
                500 + index,
                name,
                resname,
                chain,
                resnum,
                (center[0] + offset, center[1] + offset, center[2]),
                hetero=True,
            )
        )
    return lines


def pdb(*blocks):
    return "\n".join([line for block in blocks for line in block] + ["END", ""])


# Two "homologs": same ring of residues, in different coordinate frames and
# under different numbering, differing at one position. That is the real case
# in miniature -- 2X15 and 2PAA are both PGK, and their equivalent residues are
# numbered 242 and 241.
TARGET_RESIDUES = ["GLY", "ALA", "VAL", "TYR", "LEU", "ASP", "PRO", "PHE"]
COUNTER_RESIDUES = ["GLY", "ALA", "VAL", "PHE", "LEU", "ASP", "PRO", "PHE"]


@pytest.fixture
def target():
    return parse_structure(
        pdb(
            protein_shell(TARGET_RESIDUES, first=240, center=(0.0, 0.0, 0.0)),
            adenine(center=(0.0, 0.0, 0.0)),
        ),
        "target",
    )


@pytest.fixture
def counter():
    """The same pocket, offset in space and numbered one lower."""
    return parse_structure(
        pdb(
            protein_shell(COUNTER_RESIDUES, first=239, center=(40.0, 10.0, -5.0)),
            adenine(center=(40.0, 10.0, -5.0)),
        ),
        "counter",
    )


class TestFindingTheCentre:
    def test_the_centre_is_the_adenine_not_the_whole_ligand(self, target):
        centre = ligand_center(target, "ATP")

        assert centre.rule == "adenine centroid"
        assert centre.as_tuple() == pytest.approx((0.0, 0.0, 0.0), abs=0.2)

    def test_the_rule_travels_with_the_centre(self, target):
        """A centre is the one docking input a score cannot be checked against."""
        centre = ligand_center(target, "ATP")

        assert "adenine centroid" in centre.describe()
        assert "ATP" in centre.describe()

    def test_two_candidate_ligands_are_refused_rather_than_ranked(self):
        """2X15 carries ATP and ADP; picking the first is a coin toss."""
        model = parse_structure(
            pdb(
                protein_shell(TARGET_RESIDUES, first=240),
                adenine(resnum=900, resname="ATP"),
                adenine(resnum=901, resname="ADP", center=(1.0, 0.0, 0.0)),
            ),
            "two",
        )

        with pytest.raises(PocketError, match="2 ligands match"):
            ligand_center(model)

    def test_naming_the_ligand_resolves_the_ambiguity(self):
        model = parse_structure(
            pdb(
                protein_shell(TARGET_RESIDUES, first=240),
                adenine(resnum=900, resname="ATP"),
                adenine(resnum=901, resname="ADP", center=(1.0, 0.0, 0.0)),
            ),
            "two",
        )

        assert ligand_center(model, "ADP").as_tuple()[0] == pytest.approx(1.0, abs=0.2)

    def test_a_missing_ligand_names_what_is_actually_there(self, target):
        with pytest.raises(PocketError, match="ATP"):
            ligand_center(target, "STI")

    def test_solvent_is_never_a_pocket_anchor(self):
        model = parse_structure(
            pdb(
                protein_shell(TARGET_RESIDUES, first=240),
                adenine(resnum=900, resname="ATP"),
                [atom(800, "S", "SO4", "A", 950, (9.0, 9.0, 9.0), hetero=True)],
            ),
            "with_sulfate",
        )

        assert ligand_center(model).rule == "adenine centroid"


class TestResidueFallback:
    def test_an_apo_pocket_can_be_centred_on_its_own_residue_numbers(self, target):
        centre = residue_center(target, [240, 241, 242, 243], chain="A")

        assert centre.rule == "residue centroid"

    def test_numbers_from_another_entry_fail_loudly(self, target):
        """The defect this module exists for: numbering is per-entry.

        A number that is absent must raise. The failure mode being prevented is
        the one where it is *present* but means a different residue, which no
        library can catch -- hence the message, which tells the caller where
        the numbers must come from.
        """
        with pytest.raises(PocketError) as excinfo:
            residue_center(target, [240, 9001], chain="A")

        assert "9001" in str(excinfo.value)
        assert "per-entry" in str(excinfo.value)


class TestCorrespondence:
    def test_the_same_pocket_corresponds_across_frames_and_numbering(
        self, target, counter
    ):
        """Different coordinates, different numbers, one pocket."""
        a = pocket_lining(target, ligand_center(target, "ATP"))
        b = pocket_lining(counter, ligand_center(counter, "ATP"))

        result = compare_linings(a, b, "target", "counter")

        assert result.holds
        assert result.aligned == len(TARGET_RESIDUES)

    def test_it_names_the_position_where_the_two_differ(self, target, counter):
        """The substitution is the output, not just the sanity check.

        These are the only positions at which a pose can tell the two receptors
        apart, which is why the workflow reads them off this rather than off a
        residue list written down in advance.
        """
        a = pocket_lining(target, ligand_center(target, "ATP"))
        b = pocket_lining(counter, ligand_center(counter, "ATP"))

        result = compare_linings(a, b, "target", "counter")

        assert [(x.name, y.name) for x, y in result.substitutions] == [("TYR", "PHE")]
        assert "TYR243/PHE242" in result.describe()

    def test_a_different_site_does_not_correspond(self, target):
        """A box on the wrong pocket must not pass as the right one."""
        pocket = pocket_lining(target, ligand_center(target, "ATP"))
        elsewhere = [
            LiningResidue("A", n, name, 3.0)
            for n, name in enumerate(["TRP", "ARG", "GLU", "HIS", "SER"], start=10)
        ]

        result = compare_linings(pocket, elsewhere)

        assert not result.holds
        assert result.identity < MIN_CORRESPONDENCE

    def test_an_empty_lining_never_corresponds(self):
        """A centre that touches no protein is not a pocket to compare."""
        result = compare_linings([], [LiningResidue("A", 1, "GLY", 1.0)])

        assert not result.holds
        assert result.identity == 0.0


FILLER_CYCLE = ["SER", "ALA", "GLY", "THR", "VAL", "LEU", "ILE", "PRO", "PHE", "TRP"]


def long_chain(pocket_resnames, chain="A", first=240, center=(0.0, 0.0, 0.0), shift=0):
    """A pocket ring plus enough distant residues to judge the numbering on.

    The filler cycles through residue types rather than repeating one, so that
    a numbering offset shows up as disagreement. All-serine filler would agree
    with itself at any offset and make the check useless.
    """
    lines = protein_shell(pocket_resnames, chain, first, center=center)
    start = first + len(pocket_resnames)
    for index in range(60):
        lines.append(
            atom(
                900 + index,
                "CA",
                FILLER_CYCLE[(index + shift) % len(FILLER_CYCLE)],
                chain,
                start + index,
                (center[0] + 100.0 + index, center[1], center[2]),
            )
        )
    return lines


class TestWhetherNumberingCanBeTrusted:
    """Pairing by residue number is right only when the entries agree on it."""

    def test_two_entries_numbering_alike_are_recognised(self):
        from api.graph.workflows.pocket import numbering_is_shared

        a = parse_structure(pdb(long_chain(TARGET_RESIDUES, first=240)), "a")
        b = parse_structure(
            pdb(long_chain(COUNTER_RESIDUES, first=240, center=(40.0, 0.0, 0.0))), "b"
        )

        assert numbering_is_shared(a, b, "A", "A")

    def test_a_one_residue_offset_is_caught(self):
        """2X15 and 4O33 are both human PGK1 and differ by exactly this."""
        from api.graph.workflows.pocket import numbering_is_shared

        a = parse_structure(pdb(long_chain(TARGET_RESIDUES, first=240)), "a")
        b = parse_structure(
            pdb(long_chain(COUNTER_RESIDUES, first=239, shift=1)), "b"
        )

        assert not numbering_is_shared(a, b, "A", "A")

    def test_too_little_overlap_is_not_a_conclusion(self):
        """A pocket's worth of residues cannot establish a numbering."""
        from api.graph.workflows.pocket import numbering_is_shared

        a = parse_structure(pdb(protein_shell(TARGET_RESIDUES, first=240)), "a")
        b = parse_structure(pdb(protein_shell(TARGET_RESIDUES, first=240)), "b")

        assert not numbering_is_shared(a, b, "A", "A")


class TestPairingBySharedNumbering:
    """The defect the real CACHE files exposed.

    Two co-crystals of one pocket hold ligands of different sizes, so their
    lining shells are not the same set of residues. Aligning the residue-type
    strings then slides out of register and reports a substitution between two
    residues that are not the same position at all. On the challenge's own
    files that paired TYR242 with SER256 and hid the one difference the whole
    selectivity argument rests on.
    """

    @pytest.fixture
    def models(self):
        a = parse_structure(
            pdb(long_chain(TARGET_RESIDUES, first=240), adenine()), "a"
        )
        b = parse_structure(
            pdb(
                long_chain(COUNTER_RESIDUES, first=240, center=(40.0, 0.0, 0.0)),
                adenine(center=(40.0, 0.0, 0.0)),
            ),
            "b",
        )
        return a, b

    def test_the_substitution_is_reported_at_its_own_position(self, models):
        a, b = models
        lining_a = pocket_lining(a, ligand_center(a, "ATP"), chain="A")
        lining_b = pocket_lining(b, ligand_center(b, "ATP"), chain="A")

        result = compare_linings(
            lining_a, lining_b, "a", "b", model_a=a, model_b=b, chain_a="A", chain_b="A"
        )

        assert [(x.number, x.name, y.number, y.name) for x, y in result.substitutions] == [
            (243, "TYR", 243, "PHE")
        ]

    def test_a_position_missing_from_one_shell_is_still_compared(self, models):
        """The bulkier ligand's shell can miss the residue that matters.

        Dropping it would make the two pockets look identical, which is the
        most dangerous possible answer: it says there is nothing to be
        selective on.
        """
        a, b = models
        lining_a = pocket_lining(a, ligand_center(a, "ATP"), chain="A")
        lining_b = [r for r in pocket_lining(b, ligand_center(b, "ATP"), chain="A")
                    if r.number != 243]

        result = compare_linings(
            lining_a, lining_b, "a", "b", model_a=a, model_b=b, chain_a="A", chain_b="A"
        )

        assert [(x.name, y.name) for x, y in result.substitutions] == [("TYR", "PHE")]

    def test_offset_numbering_still_falls_back_to_alignment(self):
        """Pairing by number would be nonsense here, so it must not be used."""
        a = parse_structure(
            pdb(long_chain(TARGET_RESIDUES, first=240), adenine()), "a"
        )
        b = parse_structure(
            pdb(
                long_chain(
                    COUNTER_RESIDUES, first=239, center=(40.0, 0.0, 0.0), shift=1
                ),
                adenine(center=(40.0, 0.0, 0.0)),
            ),
            "b",
        )
        lining_a = pocket_lining(a, ligand_center(a, "ATP"), chain="A")
        lining_b = pocket_lining(b, ligand_center(b, "ATP"), chain="A")

        result = compare_linings(
            lining_a, lining_b, "a", "b", model_a=a, model_b=b, chain_a="A", chain_b="A"
        )

        assert result.holds
        assert [(x.name, y.name) for x, y in result.substitutions] == [("TYR", "PHE")]

    def test_without_models_the_alignment_path_is_used(self, models):
        """Callers that pass only linings keep the behaviour they had."""
        a, b = models
        lining_a = pocket_lining(a, ligand_center(a, "ATP"), chain="A")
        lining_b = pocket_lining(b, ligand_center(b, "ATP"), chain="A")

        result = compare_linings(lining_a, lining_b, "a", "b")

        assert result.holds


class TestStrippingForDocking:
    """A supplied holo structure still has its pocket occupied."""

    def test_the_bound_ligand_is_removed(self, target):
        from api.graph.workflows.pocket import parse_structure, receptor_pdb

        stripped = parse_structure(receptor_pdb(target), "stripped")

        hetero = [
            r for chain in stripped for r in chain if r.id[0].strip()
        ]
        assert hetero == []

    def test_the_protein_survives_intact(self, target):
        from api.graph.workflows.pocket import parse_structure, receptor_pdb

        stripped = parse_structure(receptor_pdb(target), "stripped")

        assert [r.get_resname() for chain in stripped for r in chain] == (
            TARGET_RESIDUES
        )

    def test_the_pocket_is_still_there_to_dock_into(self, target):
        """Removing the ligand must not move the box off the pocket."""
        from api.graph.workflows.pocket import parse_structure, receptor_pdb

        centre = ligand_center(target, "ATP")
        stripped = parse_structure(receptor_pdb(target), "stripped")

        assert len(pocket_lining(stripped, centre)) == len(TARGET_RESIDUES)

    def test_an_ion_written_as_an_atom_record_is_still_removed(self):
        """CACHE #7's PGK2_cmp21_1.pdb writes its chlorides as ATOM records.

        A hetero-flag filter keeps them, and Vina's receptor preparation then
        rejects the whole file: 'atom type L is not a valid AutoDock type'.
        """
        from api.graph.workflows.pocket import parse_structure, receptor_pdb

        model = parse_structure(
            pdb(
                protein_shell(TARGET_RESIDUES, first=240),
                [atom(700, "CL", "CL", "E", 1, (30.0, 30.0, 30.0))],
            ),
            "with_ions",
        )

        assert "CL" not in receptor_pdb(model)

    def test_named_waters_survive_into_the_receptor(self):
        from api.graph.workflows.pocket import receptor_pdb, residue_key, waters

        model = parse_structure(
            pdb(
                protein_shell(TARGET_RESIDUES, first=240),
                [atom(700, "O", "HOH", "S", 1, (1.0, 1.0, 1.0), hetero=True)],
            ),
            "wet",
        )
        keep = {residue_key(w) for w in waters(model)}

        assert "HOH" in receptor_pdb(model, keep)

    def test_the_keep_list_is_keyed_on_something_that_survives_writing(self):
        """PDBIO re-parents a bare model, which changes every residue's full
        id and caches the new one. Keying on it meant the chosen waters were
        silently dropped -- the receptor still prepared, still docked, and
        still returned a score."""
        from api.graph.workflows.pocket import receptor_pdb, waters

        model = parse_structure(
            pdb(
                protein_shell(TARGET_RESIDUES, first=240),
                [atom(700, "O", "HOH", "S", 1, (1.0, 1.0, 1.0), hetero=True)],
            ),
            "wet",
        )
        stale = {w.get_full_id() for w in waters(model)}

        assert "HOH" not in receptor_pdb(model, stale)

    def test_unnamed_waters_are_still_dropped(self):
        from api.graph.workflows.pocket import receptor_pdb

        model = parse_structure(
            pdb(
                protein_shell(TARGET_RESIDUES, first=240),
                [atom(700, "O", "HOH", "S", 1, (1.0, 1.0, 1.0), hetero=True)],
            ),
            "wet",
        )

        assert "HOH" not in receptor_pdb(model)

    def test_a_ligand_only_structure_refuses_rather_than_returning_nothing(self):
        from api.graph.workflows.pocket import parse_structure, receptor_pdb

        model = parse_structure(pdb(adenine()), "ligand_only")

        with pytest.raises(PocketError, match="Nothing was left"):
            receptor_pdb(model)


class TestLining:
    def test_lining_is_sorted_so_two_pockets_align_in_sequence_order(self, target):
        lining = pocket_lining(target, ligand_center(target, "ATP"))

        assert [r.number for r in lining] == sorted(r.number for r in lining)

    def test_a_centre_in_empty_space_lines_nothing(self, target):
        from api.graph.workflows.pocket import PocketCenter

        far = PocketCenter(500.0, 500.0, 500.0, "test", "nowhere")

        assert pocket_lining(target, far) == []


class TestSharedWatersPocketLocal:
    def test_hinge_rotated_second_domain_still_recovers_pocket_waters(self):
        """A distant domain rotated by 30 deg must not shear conserved pocket waters."""
        import math
        from api.graph.workflows.pocket import PocketCenter, shared_waters

        # 8 pocket residues around origin + 60 distal domain residues around x=40 A.
        pocket_a = protein_shell(TARGET_RESIDUES, first=240, radius=6.0, center=(0.0, 0.0, 0.0))
        distal_a = [
            atom(100 + i, "CA", "ALA", "A", 1 + i, (40.0 + (i % 6) * 2.0, (i // 6) * 2.0, 0.0))
            for i in range(60)
        ]
        waters_a = [
            atom(801, "O", "HOH", "S", 3, (1.5, 0.5, 0.0), hetero=True),
            atom(802, "O", "HOH", "S", 10, (-1.5, 1.0, 0.5), hetero=True),
            atom(803, "O", "HOH", "S", 191, (0.0, -2.0, 0.2), hetero=True),
        ]

        # Second structure: pocket + waters are identical (shifted by +10, +5, 0),
        # while the 60-residue distal domain swings 35 deg around a hinge at x=20 A.
        theta = math.radians(35.0)
        c, s = math.cos(theta), math.sin(theta)
        pocket_b = protein_shell(COUNTER_RESIDUES, first=240, radius=6.0, center=(10.0, 5.0, 0.0))
        distal_b = []
        for i in range(60):
            dx = (40.0 + (i % 6) * 2.0) - 20.0
            dy = (i // 6) * 2.0
            rx = 20.0 + c * dx - s * dy + 10.0
            ry = s * dx + c * dy + 5.0
            distal_b.append(atom(100 + i, "CA", "ALA", "A", 1 + i, (rx, ry, 0.0)))
        waters_b = [
            atom(801, "O", "HOH", "S", 7, (11.5, 5.5, 0.0), hetero=True),
            atom(802, "O", "HOH", "S", 44, (8.5, 6.0, 0.5), hetero=True),
            atom(803, "O", "HOH", "S", 185, (10.0, 3.0, 0.2), hetero=True),
        ]

        model_a = parse_structure(pdb(distal_a, pocket_a, waters_a), "on_target")
        model_b = parse_structure(pdb(distal_b, pocket_b, waters_b), "off_target")
        ca = PocketCenter(0.0, 0.0, 0.0, "test", "on")
        cb = PocketCenter(10.0, 5.0, 0.0, "test", "off")

        keep_a, keep_b = shared_waters(model_a, ca, model_b, cb)
        assert len(keep_a) == 3
        assert len(keep_b) == 3

