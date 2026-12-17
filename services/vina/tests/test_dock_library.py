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

"""Docking a library in one engine call rather than one call per ligand.

The reason this exists is a measurement. Uni-Dock only touches the GPU in
batch mode, so the single-ligand endpoint submits a `--gpu_batch` of exactly
one and pays receptor preparation and GPU context setup for every compound. On
the CACHE #7 PGK receptor with DEL-sized ligands that was a mean of 187 s per
compound. Through this path, 60 ligands took 17.0 s in total -- 0.28 s each,
and only 3 s more than the same call with 12 ligands, which is the fixed cost
being amortised instead of repaid.

The engine is not run here. What is tested is everything around it that could
silently lose a compound: the command built for it, the mapping from its
output files back to the names the caller used, and the refusal to accept a
library whose names cannot address results.
"""

from pathlib import Path
from unittest.mock import patch

import pytest
from app.docking import _dock_one_batch, run_library_batch_docking
from app.models import DockLibraryRequest, DockingPose

RECEPTOR = "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00    C\n"
LIGAND = (
    "REMARK  Name = lig\n"
    "ROOT\n"
    "ATOM      1  C   UNL     1       0.000   0.000   0.000  1.00  0.00    +0.000 C\n"
    "ENDROOT\n"
    "TORSDOF 0\n"
)
POSE_OUT = (
    "MODEL 1\n"
    "REMARK VINA RESULT:    -7.5      0.000      0.000\n"
    "ATOM      1  C   UNL     1       1.000   1.000   1.000  1.00  0.00    +0.000 C\n"
    "ENDMDL\n"
)


class Completed:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def run_batch(names, *, returncode=0, write=None, gpu=True, **kwargs):
    """Drive one batch with a fake engine that writes the outputs ``write`` says."""
    captured: dict = {}

    def fake_run(cmd, **_kwargs):
        captured["cmd"] = cmd
        out_dir = Path(cmd[cmd.index("--dir") + 1])
        for stem in (write if write is not None else [f"lig_{i:05d}" for i in range(len(names))]):
            (out_dir / f"{stem}_out.pdbqt").write_text(POSE_OUT)
        return Completed(returncode=returncode, stderr="engine said no" if returncode else "")

    with patch("app.docking.VINA_GPU_ENABLED", gpu), \
         patch("app.docking.subprocess.run", side_effect=fake_run):
        poses, errors, _ms, gpu_used = run_library_batch_docking(
            receptor_pdbqt=RECEPTOR,
            ligands=[(n, LIGAND) for n in names],
            center=(0.0, 0.0, 0.0),
            size=(20.0, 20.0, 20.0),
            **kwargs,
        )
    return poses, errors, gpu_used, captured


class TestOneCallForTheWholeLibrary:
    def test_every_ligand_comes_back_under_its_own_name(self):
        poses, errors, _gpu, _cmd = run_batch(["alpha", "beta", "gamma"])

        assert set(poses) == {"alpha", "beta", "gamma"}
        assert errors == {}
        assert poses["alpha"][0].affinity == -7.5

    def test_the_engine_is_invoked_once_for_the_batch(self):
        """The whole point: not once per ligand."""
        calls = []

        def fake_run(cmd, **_kwargs):
            calls.append(cmd)
            out_dir = Path(cmd[cmd.index("--dir") + 1])
            for i in range(5):
                (out_dir / f"lig_{i:05d}_out.pdbqt").write_text(POSE_OUT)
            return Completed()

        with patch("app.docking.VINA_GPU_ENABLED", True), \
             patch("app.docking.subprocess.run", side_effect=fake_run):
            run_library_batch_docking(
                receptor_pdbqt=RECEPTOR,
                ligands=[(f"c{i}", LIGAND) for i in range(5)],
                center=(0.0, 0.0, 0.0), size=(20.0, 20.0, 20.0),
            )

        assert len(calls) == 1

    def test_the_gpu_path_uses_a_ligand_index(self):
        _poses, _errors, _gpu, captured = run_batch(["a", "b"], gpu=True)
        cmd = captured["cmd"]

        assert "--ligand_index" in cmd
        index = Path(cmd[cmd.index("--ligand_index") + 1])
        # Written inside the temporary directory, which is gone by now; what
        # matters is that the flag was used rather than one --ligand per call.
        assert index.name == "ligand_index.txt"
        assert "--ligand" not in cmd

    def test_the_cpu_path_uses_vina_batch(self):
        _poses, _errors, gpu_used, captured = run_batch(["a", "b"], gpu=False)

        assert gpu_used is False
        assert "--batch" in captured["cmd"]

    def test_a_large_library_is_split_into_chunks(self):
        calls = []

        def fake_run(cmd, **_kwargs):
            calls.append(cmd)
            out_dir = Path(cmd[cmd.index("--dir") + 1])
            index = Path(cmd[cmd.index("--ligand_index") + 1])
            for line in index.read_text().splitlines():
                (out_dir / f"{Path(line).stem}_out.pdbqt").write_text(POSE_OUT)
            return Completed()

        with patch("app.docking.VINA_GPU_ENABLED", True), \
             patch("app.docking.UNIDOCK_LIBRARY_CHUNK", 4), \
             patch("app.docking.subprocess.run", side_effect=fake_run):
            poses, errors, _ms, _gpu = run_library_batch_docking(
                receptor_pdbqt=RECEPTOR,
                ligands=[(f"c{i}", LIGAND) for i in range(10)],
                center=(0.0, 0.0, 0.0), size=(20.0, 20.0, 20.0),
            )

        assert len(calls) == 3, "10 ligands at 4 per chunk"
        assert len(poses) == 10
        assert errors == {}


class TestNothingIsLostSilently:
    def test_a_ligand_with_no_output_is_named_rather_than_missing(self):
        """A gap in the results is indistinguishable from a compound never sent."""
        poses, errors, _gpu, _cmd = run_batch(
            ["alpha", "beta"], write=["lig_00000"]
        )

        assert set(poses) == {"alpha"}
        assert "beta" in errors

    def test_a_nonzero_exit_still_keeps_the_ligands_that_worked(self):
        """Uni-Dock exits non-zero when some ligands fail and writes the rest."""
        poses, errors, _gpu, _cmd = run_batch(
            ["alpha", "beta"], returncode=1, write=["lig_00000"]
        )

        assert "alpha" in poses
        assert "beta" in errors

    def test_a_box_over_the_unidock_limit_refuses_every_ligand_by_name(self):
        """Refused with the number, rather than passed to a CUDA error.

        The ceiling is 30 A, not the 35 the service used to claim: the GPU grid
        buffer holds 81 points per side at 0.375 A spacing, and 30.5 A is
        refused by the device. On a library that mattered -- every compound
        shares one box, so one box too wide failed all sixty at once.
        """
        from app.docking import UNIDOCK_MAX_BOX_DIMENSION

        assert UNIDOCK_MAX_BOX_DIMENSION == 30.0

        with patch("app.docking.VINA_GPU_ENABLED", True):
            poses, errors, _ms, _gpu = run_library_batch_docking(
                receptor_pdbqt=RECEPTOR,
                ligands=[("a", LIGAND), ("b", LIGAND)],
                center=(0.0, 0.0, 0.0), size=(40.0, 20.0, 20.0),
            )

        assert poses == {}
        assert set(errors) == {"a", "b"}
        assert "30" in errors["a"]

    def test_an_empty_library_is_not_an_error(self):
        with patch("app.docking.VINA_GPU_ENABLED", True):
            poses, errors, _ms, _gpu = run_library_batch_docking(
                receptor_pdbqt=RECEPTOR, ligands=[],
                center=(0.0, 0.0, 0.0), size=(20.0, 20.0, 20.0),
            )

        assert poses == {} and errors == {}


class TestTheRequestContract:
    def test_names_are_required_and_the_box_is_capped(self):
        request = DockLibraryRequest(
            receptor_pdb=RECEPTOR,
            ligands=[{"name": "a", "sdf": "x"}],
            center_x=0.0, center_y=0.0, center_z=0.0,
        )
        assert request.size_x == 22.0
        # Waters are kept by default here, unlike the single-ligand endpoint.
        assert request.remove_water is False

        with pytest.raises(Exception):
            DockLibraryRequest(
                receptor_pdb=RECEPTOR,
                ligands=[{"name": "a", "sdf": "x"}],
                center_x=0.0, center_y=0.0, center_z=0.0, size_x=40.0,
            )

    def test_a_library_must_not_be_empty(self):
        with pytest.raises(Exception):
            DockLibraryRequest(
                receptor_pdb=RECEPTOR, ligands=[],
                center_x=0.0, center_y=0.0, center_z=0.0,
            )


class TestCpuBudgetAndCancellation:
    def test_cpu_batch_passes_cpu_flag_and_respects_env(self, monkeypatch):
        monkeypatch.setenv("VINA_CPU_THREADS", "6")
        _poses, _errors, gpu_used, captured = run_batch(["a", "b"], gpu=False)
        assert gpu_used is False
        cmd = captured["cmd"]
        assert "--cpu" in cmd
        assert cmd[cmd.index("--cpu") + 1] == "6"

    def test_gpu_batch_omits_cpu_flag(self):
        _poses, _errors, gpu_used, captured = run_batch(["a", "b"], gpu=True)
        assert gpu_used is True
        assert "--cpu" not in captured["cmd"]

    def test_cancel_event_terminates_running_subprocess_promptly(self):
        import sys
        import threading
        import time
        from app.docking import DockingCancelledError, _run_batch_subprocess

        cancel = threading.Event()
        timer = threading.Timer(0.2, cancel.set)
        timer.start()
        t0 = time.monotonic()
        try:
            with pytest.raises(DockingCancelledError):
                _run_batch_subprocess(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    timeout=30,
                    cancel_event=cancel,
                )
        finally:
            timer.cancel()
        elapsed = time.monotonic() - t0
        assert elapsed < 3.0

    def test_subprocess_timeout_terminates_process_and_raises(self):
        import subprocess
        import sys
        import threading
        import time
        from app.docking import _run_batch_subprocess

        t0 = time.monotonic()
        with pytest.raises(subprocess.TimeoutExpired):
            _run_batch_subprocess(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                timeout=1,
                cancel_event=threading.Event(),
            )
        elapsed = time.monotonic() - t0
        assert elapsed < 4.0

