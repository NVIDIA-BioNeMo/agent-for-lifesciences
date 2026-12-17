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

import pytest
from pydantic import ValidationError

from app.defaults import load_defaults, resolve


def test_the_file_satisfies_its_own_schema():
    params = resolve()
    assert params.model_dump(mode="json", exclude_unset=True) == load_defaults()


def test_explicit_solvent_with_the_full_protocol_is_the_default():
    params = resolve()
    assert params.explicit
    assert [s.name for s in params.active_stages()] == ["nvt_heat", "npt_restr", "npt_free"]
    assert params.prep.forcefield.protein == "amberfb15.xml"
    assert params.prep.forcefield.water == "tip3pfb.xml"
    assert params.solvent.explicit.box_shape == "dodecahedron"


def test_implicit_solvent_runs_its_own_protocol():
    params = resolve({"solvent": {"model": "implicit"}})
    assert [s.name for s in params.active_stages()] == ["warmup", "nvt"]
    assert all(s.ensemble == "NVT" for s in params.active_stages())


def test_an_override_changes_only_what_it_names():
    params = resolve({"integrator": {"temperature_k": 310.0}})
    assert params.integrator.temperature_k == 310.0
    assert params.integrator.friction_per_ps == load_defaults()["integrator"]["friction_per_ps"]
    assert params.solvent.implicit.model == "GBn2"


def test_duration_sets_the_recorded_stage_of_the_active_protocol_only():
    defaults = load_defaults()["equilibration"]
    explicit = resolve(duration_ps=1000.0)
    assert explicit.active_stages()[-1].duration_ps == 1000.0
    assert explicit.active_stages()[0].duration_ps == defaults["explicit"]["stages"][0]["duration_ps"]
    assert explicit.equilibration.implicit.stages[-1].duration_ps == defaults["implicit"]["stages"][-1]["duration_ps"]

    implicit = resolve({"solvent": {"model": "implicit"}}, duration_ps=50.0)
    assert implicit.active_stages()[-1].duration_ps == 50.0
    assert implicit.equilibration.explicit.stages[-1].duration_ps == defaults["explicit"]["stages"][-1]["duration_ps"]


def test_a_misspelt_key_is_rejected_with_its_path():
    with pytest.raises(ValueError, match="integrator.temperature"):
        resolve({"integrator": {"temperature": 310.0}})


def test_out_of_range_values_are_rejected():
    with pytest.raises(ValidationError):
        resolve({"prep": {"ph": 20.0}})
    with pytest.raises(ValidationError):
        resolve({"solvent": {"implicit": {"model": "PB"}}})
    with pytest.raises(ValidationError):
        resolve({"solvent": {"explicit": {"box_shape": "sphere"}}})


def test_each_sizing_mode_needs_its_own_value_and_no_other():
    assert resolve({"solvent": {"explicit": {"sizing": "box_size", "box_size_nm": 6.0}}}).solvent.explicit.box_size_nm == 6.0
    assert resolve({"solvent": {"explicit": {"sizing": "num_waters", "num_waters": 3000}}}).solvent.explicit.num_waters == 3000
    with pytest.raises(ValidationError, match="needs solvent.explicit.box_size_nm"):
        resolve({"solvent": {"explicit": {"sizing": "box_size"}}})
    with pytest.raises(ValidationError, match="applies only to sizing 'num_waters'"):
        resolve({"solvent": {"explicit": {"num_waters": 3000}}})


def test_implicit_solvent_refuses_npt_stages():
    npt = [{"name": "npt", "ensemble": "NPT", "duration_ps": 5.0, "timestep_fs": 2.0}]
    with pytest.raises(ValidationError, match="no barostat"):
        resolve({"solvent": {"model": "implicit"}, "equilibration": {"implicit": {"stages": npt}}})


def test_a_restraint_needs_a_strength():
    stage = {"name": "r", "ensemble": "NVT", "duration_ps": 5.0, "timestep_fs": 2.0, "restraint": "backbone"}
    with pytest.raises(ValidationError, match="restraint_k_kj_mol_nm2"):
        resolve({"equilibration": {"explicit": {"stages": [stage]}}})


def test_stages_are_replaced_whole():
    params = resolve({"equilibration": {"explicit": {"stages": [
        {"name": "only", "ensemble": "NPT", "duration_ps": 5.0, "timestep_fs": 2.0},
    ]}}})
    assert [s.name for s in params.active_stages()] == ["only"]
