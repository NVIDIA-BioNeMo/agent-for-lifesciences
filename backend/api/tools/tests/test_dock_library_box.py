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

"""How dock_library picks its search box, and why it is the median.

This is a regression test for a failure that cost a whole run. The box was
sized on the widest ligand's span, measured on the *embedded* conformer --
which RDKit hands back extended. One DEL compound with 28 rotatable bonds
extended past 30 A, so the box clamped to its old 35 A ceiling, and 35 A is
past what Uni-Dock's GPU grid buffer holds: every one of the 60 compounds in
the batch failed with a CUDA error, because they all share one box.

The docked poses of those same compounds span 14.5 to 19.0 A. An extended free
conformer is not a bound one, and the median is what survives the difference.
"""

import pytest

from api.tools.dock_library import (
    BOX_PADDING_A,
    MAX_BOX_A,
    MIN_BOX_A,
    box_for_spans,
    sdf_span,
)


def test_the_box_comes_from_the_median_not_the_widest():
    """One extended outlier must not resize the box for the whole batch."""
    typical = [15.0, 16.0, 15.5, 16.5, 15.0]

    without = box_for_spans(typical)
    with_outlier = box_for_spans(typical + [31.0])

    # Median of the typical set is 15.5, so the box is 15.5 + padding.
    assert without == pytest.approx(15.5 + BOX_PADDING_A)
    # The outlier moves the median by half a step and nowhere near the ceiling.
    # Sized on the maximum instead, this would have clamped to MAX_BOX_A and
    # failed the whole batch on the GPU.
    assert with_outlier == pytest.approx(round(15.75 + BOX_PADDING_A, 1))
    assert with_outlier < MAX_BOX_A


def test_a_small_library_still_gets_a_usable_box():
    assert box_for_spans([4.0, 5.0]) == MIN_BOX_A


def test_the_box_never_exceeds_what_the_gpu_grid_holds():
    """30 A docks and 30.5 A is refused by the device, measured by bisection."""
    assert box_for_spans([60.0, 60.0, 60.0]) == MAX_BOX_A
    assert MAX_BOX_A == 30.0


def test_a_typical_del_library_lands_near_the_measured_good_box():
    """22 A is what the benchmark docked this library at, successfully."""
    spans = [14.5, 16.0, 16.1, 16.2, 16.4, 17.1, 17.4, 17.6, 19.0]

    assert MIN_BOX_A <= box_for_spans(spans) <= 24.0


def test_an_empty_library_does_not_divide_by_zero():
    assert box_for_spans([]) == MIN_BOX_A


def test_the_span_of_an_sdf_ignores_hydrogens():
    """A united-atom receptor has none, so a span that counts them is not comparable."""
    sdf = (
        "probe\n     RDKit          3D\n\n"
        "  3  0  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   10.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   30.0000    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n"
    )

    assert sdf_span(sdf) == 10.0


@pytest.mark.parametrize("text", ["", "junk", "a\nb\nc\n"])
def test_an_unreadable_sdf_spans_nothing_rather_than_raising(text):
    assert sdf_span(text) == 0.0


class TestTheSdfRoundTrip:
    """Storing poses and reading them back must preserve the title line.

    A regression test for the bug that broke a whole run. Splitting on a bare
    ``$$$$`` and stripping each piece removes the molblock's empty first line,
    which is its title, so the counts line moves up one. The result is a file
    that still looks like an SDF, is stored without complaint, and fails to
    parse at the far end with "a docked pose written without bond orders".
    """

    POSE = (
        "\n     RDKit          3D\n\n"
        "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    1.5000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\n"
        "M  END\n"
    )

    def test_a_record_survives_being_joined_and_split(self):
        from api.tools.dock_library import join_sdf_records, split_sdf_records

        back = split_sdf_records(join_sdf_records([self.POSE, self.POSE]))

        assert len(back) == 2
        for record in back:
            lines = record.splitlines()
            assert lines[0] == "", "the title line must still be there, and empty"
            assert lines[3].startswith("  2  1"), "the counts line must be line four"

    def test_the_old_strip_based_split_broke_the_counts_line(self):
        """Kept as the demonstration of why the helpers exist."""
        joined = "\n$$$$\n".join([self.POSE.rstrip(), self.POSE.rstrip()])
        naive = [b.strip() + "\n" for b in joined.split("$$$$") if b.strip()]

        assert naive[0].splitlines()[3].startswith("    0.0000"), (
            "stripping shifted the atom block onto the counts line"
        )

    def test_a_record_still_parses_as_a_molecule_after_the_round_trip(self):
        """The property the parser at the far end actually needs."""
        from api.tools.dock_library import join_sdf_records, split_sdf_records

        record = split_sdf_records(join_sdf_records([self.POSE]))[0]
        lines = record.splitlines()

        # Line four is the counts line: atoms, bonds.
        assert int(lines[3][0:3]) == 2
        assert int(lines[3][3:6]) == 1
        # And the atoms follow it.
        assert "C" in lines[4] and "O" in lines[5]
