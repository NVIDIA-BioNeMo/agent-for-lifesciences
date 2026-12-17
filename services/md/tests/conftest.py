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

import os
from pathlib import Path

import pytest

# Tests run on the CPU platform, in the cpu-final image, whatever the host has.
os.environ.setdefault("MD_WORK_DIR", "/tmp/md-test-jobs")

FIXTURE = Path(__file__).parent / "1l2y_model1.pdb"

# A run short enough for CI: a few hundred steps on Trp-cage (about 300 atoms).
TINY_RUN = {
    "platform": {"preference": ["CPU"]},
    "solvent": {"model": "implicit"},
    "equilibration": {
        "minimize": {"max_iterations": 200},
        "implicit": {"stages": [
            {"name": "warmup", "ensemble": "NVT", "duration_ps": 0.2, "timestep_fs": 2.0},
            {"name": "nvt", "ensemble": "NVT", "duration_ps": 0.4, "timestep_fs": 4.0},
        ]},
    },
    "output": {"trajectory_interval_ps": 0.04, "state_data_interval_ps": 0.04, "peek_frame_interval_ps": 0.2},
}
# The full explicit protocol, a few hundred steps per stage: about 3,300 atoms for trp-cage.
TINY_EXPLICIT = {
    "platform": {"preference": ["CPU"]},
    "equilibration": {
        "minimize": {"max_iterations": 200},
        "explicit": {"stages": [
            {"name": "nvt_heat", "ensemble": "NVT", "duration_ps": 0.4, "timestep_fs": 2.0,
             "start_temperature_k": 50.0, "restraint": "heavy_solute", "restraint_k_kj_mol_nm2": 1000.0},
            {"name": "npt_restr", "ensemble": "NPT", "duration_ps": 0.4, "timestep_fs": 2.0,
             "restraint": "heavy_solute", "restraint_k_kj_mol_nm2": 100.0},
            {"name": "npt_free", "ensemble": "NPT", "duration_ps": 0.4, "timestep_fs": 4.0},
        ]},
    },
    "barostat": {"frequency_steps": 5},
    "output": {"trajectory_interval_ps": 0.04, "state_data_interval_ps": 0.02, "peek_frame_interval_ps": 0.2},
}
TINY_FRAMES = 10


@pytest.fixture
def trp_cage() -> str:
    return FIXTURE.read_text()
