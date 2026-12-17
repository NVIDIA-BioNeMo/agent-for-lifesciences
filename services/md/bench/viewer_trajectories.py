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

"""Spike C test data: browser-playback trajectories at 1k, 10k and 100k frames.

Starts from reporter_cost.py's 1 ns DHFR run (1,000 frames at 1 ps), makes
molecules whole and superposes them on the first frame with MDTraj (the
server-side step the roadmap proposes for Stage 4), then repeats the frames to
reach the larger counts. Only frame count and atom count matter for parsing
and playback cost, so repeating frames is a fair stand-in for longer runs.
"""

import argparse

import mdtraj

from common import OUT

FRAME_COUNTS = (1_000, 10_000, 100_000)


def prepared(trajectory: mdtraj.Trajectory) -> mdtraj.Trajectory:
    trajectory = trajectory.image_molecules(inplace=False)
    protein = trajectory.topology.select("protein and name CA")
    return trajectory.superpose(trajectory, frame=0, atom_indices=protein)


def write_set(trajectory: mdtraj.Trajectory, label: str, formats: tuple[str, ...], counts: tuple[int, ...]) -> None:
    trajectory[0].save_pdb(str(OUT / f"viewer_{label}_topology.pdb"))
    for count in counts:
        repeats = count // trajectory.n_frames
        tiled = mdtraj.join([trajectory] * repeats, check_topology=False) if repeats > 1 else trajectory
        for fmt in formats:
            path = OUT / f"viewer_{label}_{count // 1000}k.{fmt}"
            tiled.save(str(path))
            print(path.name, tiled.n_frames, tiled.n_atoms, path.stat().st_size, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(OUT / "dhfr_xtc_all.xtc"))
    args = parser.parse_args()

    full = mdtraj.load(args.source, top=str(OUT / "dhfr_system.pdb"))
    full = prepared(full)
    protein = full.atom_slice(full.topology.select("protein"))
    write_set(protein, "protein", ("dcd", "xtc"), FRAME_COUNTS)
    write_set(full, "system", ("dcd", "xtc"), FRAME_COUNTS[:2])


if __name__ == "__main__":
    main()
