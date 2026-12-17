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

"""Who decides whether a receptor keeps its water, and which engine ran.

Grouped together because they are the same defect twice: a decision the
caller could not see and could not change, where the wrong answer still
produces a plausible score.

Dry is the right default and the wrong answer for some pockets: on CACHE #7's
PGK2 controls, keeping the conserved waters moves redocking from 4.8 and 7.6 A
to 1.8 and 2.0. So the decision has to be reachable, and it has to be honest --
a receptor that silently loses the waters the caller asked to keep still
prepares, still docks and still returns a score, which is the worst way for
this to go wrong.
"""

import inspect

import pytest
from app.models import DockAutoRequest
from app.pipeline import run_auto_dock
from app.preparation import _filter_pdb_content

PROTEIN = (
    "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C"
)
WATER = (
    "HETATM    2  O   HOH S 101      1.000   1.000   1.000  1.00  0.00           O"
)
LIGAND = (
    "HETATM    3  C1  LIG A 501      2.000   2.000   2.000  1.00  0.00           C"
)
STRUCTURE = "\n".join([PROTEIN, WATER, LIGAND, "END"])


class TestWaterAnswersToItsOwnFlag:
    def test_removing_heteroatoms_does_not_take_the_water_with_it(self):
        """The trap: water is a HETATM, so folding it into the heteroatom rule
        makes remove_water=False mean nothing."""
        kept = _filter_pdb_content(
            STRUCTURE, remove_water=False, remove_heteroatoms=True
        )

        assert "HOH" in kept
        assert "LIG" not in kept

    def test_the_default_is_still_dry(self):
        kept = _filter_pdb_content(
            STRUCTURE, remove_water=True, remove_heteroatoms=True
        )

        assert "HOH" not in kept
        assert "LIG" not in kept

    def test_water_can_be_dropped_while_a_cofactor_stays(self):
        kept = _filter_pdb_content(
            STRUCTURE, remove_water=True, remove_heteroatoms=False
        )

        assert "HOH" not in kept
        assert "LIG" in kept

    @pytest.mark.parametrize("remove_water", [True, False])
    @pytest.mark.parametrize("remove_heteroatoms", [True, False])
    def test_the_protein_always_survives(self, remove_water, remove_heteroatoms):
        kept = _filter_pdb_content(STRUCTURE, remove_water, remove_heteroatoms)

        assert "ALA" in kept


class TestTheOptionsAreReachable:
    """They were not. `dock-auto` passed `remove_water=True` as a literal, so
    no caller of the docking tool could keep a water however it asked."""

    def test_dock_auto_accepts_both_options(self):
        fields = DockAutoRequest.model_fields

        assert "remove_water" in fields
        assert "remove_heteroatoms" in fields

    def test_the_defaults_are_the_behaviour_callers_already_had(self):
        fields = DockAutoRequest.model_fields

        assert fields["remove_water"].default is True
        assert fields["remove_heteroatoms"].default is True

    def test_the_pipeline_takes_them_rather_than_deciding_for_itself(self):
        parameters = inspect.signature(run_auto_dock).parameters

        assert parameters["remove_water"].default is True
        assert parameters["remove_heteroatoms"].default is True

    def test_no_literal_water_decision_is_left_in_the_pipeline(self):
        """Source-level, because the defect was a hardcoded argument that no
        behavioural test could see: everything still worked, just dry."""
        from pathlib import Path

        source = Path(inspect.getfile(run_auto_dock)).read_text(encoding="utf-8")

        assert "remove_water=True" not in source
        assert "remove_water=remove_water" in source


class TestTheEngineAnnouncesItself:
    """A campaign ran entirely on CPU Vina on a box with two GPUs and a
    Uni-Dock image already built, because nothing ever said which engine was
    in use. Graceful downgrade is fine; quiet downgrade is not."""

    def test_the_engine_is_stated_even_when_nothing_went_wrong(self):
        from app.docking import engine_status

        assert "Docking engine:" in engine_status()

    def test_the_cpu_line_says_how_to_get_the_other_one(self):
        from app import docking

        if docking.DOCKING_ENGINE != "vina":
            pytest.skip("this image resolved Uni-Dock")

        assert "AEVOM_DOCKING_ENGINE=unidock" in docking.engine_status()

    def test_a_downgrade_is_distinguishable_from_a_choice(self):
        """`vina` because it was asked for, and `vina` because Uni-Dock was
        missing, are the same engine and very different situations."""
        from app.docking import verify_docking_engine

        chosen, notice = verify_docking_engine("vina", "/nowhere/unidock")
        downgraded, warning = verify_docking_engine("unidock", "/nowhere/unidock")

        assert (chosen, notice) == ("vina", None)
        assert downgraded == "vina"
        assert warning and "falling back to CPU Vina" in warning

    def test_notices_are_collected_rather_than_logged_at_import(self):
        """main.py imports this module above its logging.basicConfig call, so
        a warning emitted at import goes out through logging's last-resort
        handler -- unformatted, and easy to lose in uvicorn's startup noise."""
        from app import docking

        assert isinstance(docking.ENGINE_NOTICES, tuple)
        assert isinstance(docking.ENGINE_DOWNGRADED, bool)

    def test_log_engine_status_emits_the_engine_and_every_notice(self):
        import logging

        from app import docking

        emitted = []

        class Capture(logging.Logger):
            def info(self, message, *args, **kwargs):
                emitted.append(("info", message))

            def warning(self, message, *args, **kwargs):
                emitted.append(("warning", message))

        docking.log_engine_status(Capture("capture"))

        assert ("info", docking.engine_status()) in emitted
        assert [m for level, m in emitted if level == "warning"] == list(
            docking.ENGINE_NOTICES
        )

    def test_the_result_records_which_engine_produced_it(self):
        from app.models import DockResponse

        assert "engine" in DockResponse.model_fields

    def test_info_reports_the_engine_and_why_it_differs(self):
        from app.models import VinaInfoResponse

        fields = VinaInfoResponse.model_fields
        assert "engine" in fields
        assert "engine_downgraded" in fields
        assert "engine_notices" in fields


class TestSearchModeReachesTheSingleLigandPath:
    """Uni-Dock's thoroughness preset was only ever sent on the batch path, so
    the Dockerfile's `UNIDOCK_SEARCH_MODE=balance` did nothing for any ligand
    under the rotatable-bond threshold -- which is most of them."""

    def test_a_preset_replaces_exhaustiveness_rather_than_joining_it(self):
        from pathlib import Path

        from app.docking import _mode_arguments

        args = _mode_arguments("search", 32, 9, 3.0, Path("/tmp/out.pdbqt"), "detail")

        assert "--search_mode" in args
        assert args[args.index("--search_mode") + 1] == "detail"
        assert "--exhaustiveness" not in args

    def test_without_a_preset_the_caller_s_exhaustiveness_is_used(self):
        from pathlib import Path

        from app.docking import _mode_arguments

        args = _mode_arguments("search", 32, 9, 3.0, Path("/tmp/out.pdbqt"))

        assert "--exhaustiveness" in args
        assert "--search_mode" not in args

    def test_the_pose_preserving_modes_take_neither(self):
        from pathlib import Path

        from app.docking import _mode_arguments

        for mode in ("local", "score"):
            args = _mode_arguments("search" if False else mode, 32, 9, 3.0,
                                   Path("/tmp/out.pdbqt"), "detail")
            assert "--search_mode" not in args, mode
            assert "--exhaustiveness" not in args, mode

    def test_a_gpu_search_defaults_to_the_ensemble_preset(self):
        """On the GPU, exhaustiveness 32 took 50 s on 3ert against 1.6 s for
        balance, so a GPU search always gets a preset unless overridden."""
        from app.docking import (
            GPU_SEARCH_MODE,
            UNIDOCK_SEARCH_MODE,
            UNIDOCK_SINGLE_SEARCH_MODE,
        )

        assert UNIDOCK_SINGLE_SEARCH_MODE == ""
        assert GPU_SEARCH_MODE == UNIDOCK_SEARCH_MODE
