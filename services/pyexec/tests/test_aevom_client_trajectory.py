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

"""Tests that all expected builtins are accessible in the pyexec sandbox."""

"""MD trajectories reach sandbox code as MDTraj objects, and plots leave it as chat images.

The trajectory helpers stream chunk files from the backend's data route to a
private temp directory, decode only the selected atoms, and refuse loads that
would exhaust memory. Served here by a real local HTTP server, because the
streamed download is part of what is under test.
"""

import base64
import glob
import http.server
import json
import os
import tempfile
import threading

import mdtraj as md
import numpy as np
import pytest

import app.aevom_client as aevom_client
from app.aevom_client import AevomClient, AevomError, ReferenceNotFoundError
from app.sandbox import SandboxContext, execute_code

FRAMES_PER_CHUNK = 5
WATERS = 3


def _topology_pdb() -> str:
    lines = ["CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1"]
    serial = 1
    for i in range(WATERS):
        for name, dx, dy in (("O", 0.0, 0.0), ("H1", 0.9, 0.0), ("H2", 0.0, 0.9)):
            lines.append(
                f"HETATM{serial:5d}  {name:<3} HOH A{i + 1:4d}    {4.0 * i + dx:8.3f}{dy:8.3f}{0.0:8.3f}"
                f"  1.00  0.00           {name[0]}"
            )
            serial += 1
    return "\n".join(lines) + "\nEND\n"


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("traj")
    pdb = _topology_pdb()
    (tmp / "top.pdb").write_text(pdb)
    top = md.load(str(tmp / "top.pdb"))
    blobs = {"pdb_top00001": pdb.encode()}
    for chunk in range(2):
        xyz = np.repeat(top.xyz, FRAMES_PER_CHUNK, axis=0) + 0.01 * np.arange(FRAMES_PER_CHUNK)[:, None, None]
        trajectory = md.Trajectory(
            xyz + chunk,
            top.topology,
            time=10.0 * np.arange(FRAMES_PER_CHUNK) + 10.0 * FRAMES_PER_CHUNK * chunk,
            unitcell_lengths=np.full((FRAMES_PER_CHUNK, 3), 2.0),
            unitcell_angles=np.full((FRAMES_PER_CHUNK, 3), 90.0),
        )
        trajectory.save_xtc(str(tmp / f"chunk{chunk}.xtc"))
        blobs[f"xtc_chunk000{chunk}"] = (tmp / f"chunk{chunk}.xtc").read_bytes()
    return blobs


@pytest.fixture(scope="module")
def backend(artifacts):
    stored: dict[str, bytes] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            reference = self.path.rsplit("/", 1)[-1]
            if reference not in artifacts:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("X-Data-Type", reference.split("_", 1)[0])
            self.end_headers()
            self.wfile.write(artifacts[reference])

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reference = f"{payload['data_type']}_{len(stored) + 1:08x}"
            stored[reference] = base64.b64decode(payload["content_base64"])
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": True, "reference": reference}).encode())

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", stored
    server.shutdown()


@pytest.fixture
def client(backend, artifacts):
    url, _ = backend
    return AevomClient(session_token="tok", backend_url=url, allowed_refs=set(artifacts))


CHUNKS = ["xtc_chunk0000", "xtc_chunk0001"]


def _leftover_temp_dirs():
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "aevom-traj-*")))


class TestLoadTrajectory:
    def test_chunks_join_in_order_with_their_time_and_box(self, client):
        t = client.load_trajectory(CHUNKS, "pdb_top00001")
        assert (t.n_frames, t.n_atoms) == (2 * FRAMES_PER_CHUNK, 3 * WATERS)
        assert np.allclose(t.time, 10.0 * np.arange(2 * FRAMES_PER_CHUNK))
        assert np.allclose(t.unitcell_lengths, 2.0)

    def test_stride_applies_within_each_chunk(self, client):
        t = client.load_trajectory(CHUNKS, "pdb_top00001", stride=2)
        assert t.n_frames == 2 * 3
        assert np.allclose(t.time, [0, 20, 40, 50, 70, 90])

    def test_selection_decodes_only_those_atoms(self, client):
        t = client.load_trajectory(CHUNKS[0], "pdb_top00001", selection="name O")
        assert t.n_atoms == WATERS
        assert {a.name for a in t.topology.atoms} == {"O"}

    def test_temp_files_are_removed(self, client):
        before = _leftover_temp_dirs()
        client.load_trajectory(CHUNKS, "pdb_top00001")
        assert _leftover_temp_dirs() == before

    def test_too_large_a_load_is_refused_with_advice(self, client, monkeypatch):
        monkeypatch.setattr(aevom_client, "TRAJECTORY_MEMORY_LIMIT_BYTES", 100)
        with pytest.raises(AevomError) as excinfo:
            client.load_trajectory(CHUNKS, "pdb_top00001")
        message = str(excinfo.value)
        assert "10 frames x 9 atoms" in message
        assert "selection=" in message and "stride=" in message and "iter_trajectory" in message

    def test_a_reference_that_is_not_a_trajectory_is_refused(self, client):
        with pytest.raises(AevomError, match="not a trajectory"):
            client.load_trajectory("pdb_top00001", "pdb_top00001")

    def test_a_missing_chunk_is_reported(self, backend):
        url, _ = backend
        client = AevomClient(session_token="tok", backend_url=url)
        with pytest.raises(ReferenceNotFoundError):
            client.load_trajectory("xtc_missing00", "pdb_top00001")

    def test_topology_lists_the_atoms(self, client):
        top = client.load_topology("pdb_top00001")
        assert len(top.select("water and name O")) == WATERS


class TestIterTrajectory:
    def test_one_trajectory_per_chunk(self, client):
        before = _leftover_temp_dirs()
        chunks = list(client.iter_trajectory(CHUNKS, "pdb_top00001", selection="name O"))
        assert [c.n_frames for c in chunks] == [FRAMES_PER_CHUNK, FRAMES_PER_CHUNK]
        assert all(c.n_atoms == WATERS for c in chunks)
        assert chunks[1].time[0] == pytest.approx(10.0 * FRAMES_PER_CHUNK)
        assert _leftover_temp_dirs() == before

    def test_the_memory_guard_applies_per_chunk(self, client, monkeypatch):
        monkeypatch.setattr(aevom_client, "TRAJECTORY_MEMORY_LIMIT_BYTES", 100)
        with pytest.raises(AevomError, match="would take"):
            next(client.iter_trajectory(CHUNKS, "pdb_top00001"))


class TestShowFigure:
    def test_stores_a_png_and_returns_the_markdown_that_shows_it(self, client, backend, capsys):
        import matplotlib.pyplot as plt

        _, stored = backend
        fig, ax = plt.subplots()
        ax.plot([0, 1], [1, 0])
        markdown = client.show_figure(fig, caption="Water O-O RDF")

        reference = markdown.split("/api/images/")[1].rstrip(")")
        assert markdown == f"![Water O-O RDF](/api/images/{reference})"
        assert reference.startswith("png_")
        assert stored[reference][:8] == b"\x89PNG\r\n\x1a\n"
        printed = capsys.readouterr().out
        assert markdown in printed and "in your reply" in printed
        assert plt.get_fignums() == []

    def test_defaults_to_the_current_figure(self, client):
        import matplotlib.pyplot as plt

        plt.plot([1, 2, 3])
        assert client.show_figure().startswith("![plot](/api/images/png_")


class TestInTheSandbox:
    def test_an_rdf_end_to_end(self, backend, artifacts):
        url, _ = backend
        context = SandboxContext(session_token="tok", backend_url=url, allowed_refs=set(artifacts))
        code = (
            "import mdtraj as md\n"
            "import matplotlib.pyplot as plt\n"
            f"t = aevom.load_trajectory({CHUNKS!r}, 'pdb_top00001', selection='name O', stride=2)\n"
            "r, g = md.compute_rdf(t, t.topology.select_pairs('all', 'all'), r_range=(0.1, 0.9))\n"
            "fig, ax = plt.subplots()\n"
            "ax.plot(r, g)\n"
            "result = aevom.show_figure(fig, caption='RDF')\n"
        )
        result = execute_code(code, sandbox_context=context, timeout_seconds=60)
        assert result["success"] is True, result["error"]
        assert result["result"].startswith("![RDF](/api/images/png_")

    @pytest.mark.parametrize("call", [
        "md.load('xtc_2ab51a87', top='pdb_7aaa2622')",
        "md.load_topology(aevom_text)",
        "md.load(['xtc_2ab51a87', 'xtc_c72412af'], top=None)",
    ])
    def test_mdtraj_loaders_point_to_the_aevom_helpers(self, call):
        result = execute_code(f"import mdtraj as md\naevom_text = 'HETATM    1  O\\nEND\\n'\nresult = {call}")
        assert result["success"] is False
        assert "aevom.load_trajectory(trajectory_refs=" in result["error"]
        assert "aevom.load_topology" in result["error"]

    def test_mdtraj_helpers_that_are_not_loaders_are_untouched(self):
        result = execute_code("import mdtraj as md\nresult = md.load.__name__ + ' ' + str(callable(md.compute_rdf))")
        assert result["success"] is True, result["error"]
        assert result["result"] == "load True"

    @pytest.mark.parametrize("code", [
        "import mdtraj.nmr",
        "from mdtraj import compute_chemical_shifts",
        "import mdtraj as md\nmd.chemical_shifts_shiftx2",
        "import mdtraj as md\nmd.nmr",
    ])
    def test_the_external_program_wrappers_stay_out(self, code):
        result = execute_code(code)
        assert result["success"] is False
        assert "not allowed" in result["error"]
