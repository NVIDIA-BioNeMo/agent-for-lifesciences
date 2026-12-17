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

"""MD trajectory loading, memory checks, and selection guidance for AevomClient."""

import os
import sys
import tempfile
from typing import Any, Optional, Union

from .errors import AevomError

# Decoded frames cost 12 bytes per atom (float32 xyz). Past this, the sandbox
# would swap or be killed before an analysis finishes.
TRAJECTORY_MEMORY_LIMIT_BYTES = 2 << 30

# Thresholds for warning when load_trajectory(..., selection=None) decodes an
# explicit-solvent system without atom selection.
TRAJECTORY_UNSELECTED_WARN_ATOMS = 5_000
TRAJECTORY_UNSELECTED_WARN_COORDS = 2_000_000

_TRAJECTORY_FORMATS = ("xtc", "dcd")


def _trajectory_format(reference: str) -> str:
    data_type = reference.split("_", 1)[0]
    if data_type not in _TRAJECTORY_FORMATS:
        raise AevomError(
            f"'{reference}' is not a trajectory; give xtc or dcd references "
            "(job_status lists an MD job's)."
        )
    return data_type


def _frame_count(path: str) -> int:
    """Frames in a trajectory file, read from its frame headers without decoding coordinates."""
    from mdtraj.formats import DCDTrajectoryFile, XTCTrajectoryFile

    reader = XTCTrajectoryFile if path.endswith(".xtc") else DCDTrajectoryFile
    with reader(path) as trajectory:
        return len(trajectory)


def _resolve_trajectory_memory_limit() -> int:
    """Read ``TRAJECTORY_MEMORY_LIMIT_BYTES``, respecting monkeypatches on ``app.aevom_client``."""
    facade = sys.modules.get("app.aevom_client")
    if facade is not None and hasattr(facade, "TRAJECTORY_MEMORY_LIMIT_BYTES"):
        return int(getattr(facade, "TRAJECTORY_MEMORY_LIMIT_BYTES"))
    return TRAJECTORY_MEMORY_LIMIT_BYTES


def _check_trajectory_memory(
    n_frames: int, n_atoms: int, selection: Optional[str], stride: int
) -> None:
    limit_bytes = _resolve_trajectory_memory_limit()
    needed = n_frames * n_atoms * 12
    if needed <= limit_bytes:
        return
    raise AevomError(
        f"Loading {n_frames} frames x {n_atoms} atoms would take {needed / 2**30:.1f} GB "
        f"(limit {limit_bytes / 2**30:.0f} GB; selection={selection!r}, stride={stride}). "
        "Load only the atoms the analysis needs (selection=...), keep every n-th frame (stride=n), "
        "or go chunk by chunk with aevom.iter_trajectory()."
    )


def _warn_unselected_solvent_trajectory(
    n_frames: int, n_atoms: int, selection: Optional[str], stride: int
) -> None:
    """Emit a proactive stdout warning when loading an unselected explicit-solvent system."""
    if selection is not None:
        return
    facade = sys.modules.get("app.aevom_client")
    atom_threshold = int(
        getattr(facade, "TRAJECTORY_UNSELECTED_WARN_ATOMS", TRAJECTORY_UNSELECTED_WARN_ATOMS)
        if facade is not None
        else TRAJECTORY_UNSELECTED_WARN_ATOMS
    )
    coord_threshold = int(
        getattr(facade, "TRAJECTORY_UNSELECTED_WARN_COORDS", TRAJECTORY_UNSELECTED_WARN_COORDS)
        if facade is not None
        else TRAJECTORY_UNSELECTED_WARN_COORDS
    )
    if n_atoms > atom_threshold and (n_frames * n_atoms) > coord_threshold:
        sys.stdout.write(
            f"Warning: loading {n_frames} frames x {n_atoms} atoms without an atom "
            f"selection ({n_frames * n_atoms:,} atom-frames, likely including explicit "
            "solvent). Pass selection='protein' (or 'water and name O'), increase "
            f"stride={max(stride * 2, 10)}, or stream chunks with "
            "aevom.iter_trajectory(...) to avoid timeouts.\n"
        )


class ClientTrajectoriesMixin:
    """MDTraj topology and trajectory streaming helpers for ``AevomClient``."""

    _download_to_file: Any
    load_pdb: Any

    def _topology_file(self, topology_ref: str, directory: str) -> str:
        path = os.path.join(directory, f"{topology_ref}.pdb")
        with open(path, "w") as out:
            out.write(self.load_pdb(topology_ref))
        return path

    def load_topology(self, topology_ref: str) -> Any:
        """Load a stored PDB as an MDTraj ``Topology`` (atoms, residues, chains, bonds).

        Use it to choose atoms before loading a trajectory, e.g.
        ``top.select("water and name O")`` or ``top.select("protein and backbone")``.

        Args:
            topology_ref: A ``pdb`` reference, e.g. an MDsm's
                ``recorded_topology_ref`` or an MDeq's ``topology_ref``.

        Returns:
            mdtraj.Topology
        """
        import mdtraj as md

        with tempfile.TemporaryDirectory(prefix="aevom-top-") as tmp:
            return md.load_topology(self._topology_file(topology_ref, tmp))

    def load_trajectory(
        self,
        trajectory_refs: Union[str, list[str]],
        topology_ref: str,
        selection: Optional[str] = None,
        stride: int = 1,
    ) -> Any:
        """Load an MD trajectory (one or more ``xtc``/``dcd`` refs) as one MDTraj ``Trajectory``.

        MDTraj works in nm and ps. The unit cell and time of every frame come
        from the file, so periodic analyses (``md.compute_rdf``, distances with
        ``periodic=True``) handle the triclinic box as recorded.

        Args:
            trajectory_refs: A trajectory reference, or a list of an MDsm's
                chunk references in order (``job_status`` lists them); they are
                joined end to end.
            topology_ref: The ``pdb`` topology of the recorded atoms: an MDsm's
                ``recorded_topology_ref`` (the whole system, water included) or
                an MDeq's ``topology_ref`` (the protein only).
            selection: MDTraj selection of the atoms to load, e.g.
                ``"water and name O"`` or ``"protein and name CA"``. Loading
                only what an analysis needs saves memory and time.
            stride: Keep every ``stride``-th frame of each chunk.

        Returns:
            mdtraj.Trajectory

        Raises:
            AevomError: If the frames would take more than
                TRAJECTORY_MEMORY_LIMIT_BYTES of memory; select fewer atoms,
                stride, or use iter_trajectory() to go chunk by chunk.

        Example:
            import mdtraj as md
            t = aevom.load_trajectory(chunks[:1], top_ref, selection="water and name O", stride=10)
            r, g = md.compute_rdf(t, t.topology.select_pairs("all", "all"), r_range=(0.2, 1.0))
        """
        import mdtraj as md

        refs = [trajectory_refs] if isinstance(trajectory_refs, str) else list(trajectory_refs)
        if not refs:
            raise AevomError("load_trajectory needs at least one trajectory reference.")
        stride = max(1, int(stride))
        with tempfile.TemporaryDirectory(prefix="aevom-traj-") as tmp:
            top = md.load_topology(self._topology_file(topology_ref, tmp))
            atom_indices = top.select(selection) if selection else None
            paths = []
            for ref in refs:
                path = os.path.join(tmp, f"{ref}.{_trajectory_format(ref)}")
                self._download_to_file(ref, path)
                paths.append(path)
            n_atoms = top.n_atoms if atom_indices is None else len(atom_indices)
            n_frames = sum(-(-_frame_count(path) // stride) for path in paths)
            _check_trajectory_memory(n_frames, n_atoms, selection, stride)
            _warn_unselected_solvent_trajectory(n_frames, n_atoms, selection, stride)
            return md.load(paths, top=top, stride=stride, atom_indices=atom_indices)

    def iter_trajectory(
        self,
        trajectory_refs: Union[str, list[str]],
        topology_ref: str,
        selection: Optional[str] = None,
        stride: int = 1,
    ) -> Any:
        """Yield one MDTraj ``Trajectory`` per chunk, for analyses over a whole long run.

        Same arguments as load_trajectory(). Only one chunk is held at a time,
        so a 100 ns MDsm can be reduced chunk by chunk (accumulate an RMSD
        series or an RDF histogram, then plot it).

        Example:
            rmsd = []
            ref = None
            for t in aevom.iter_trajectory(chunks, top_ref, selection="protein and backbone"):
                ref = t[0] if ref is None else ref
                rmsd.extend(md.rmsd(t, ref))
        """
        import mdtraj as md

        refs = [trajectory_refs] if isinstance(trajectory_refs, str) else list(trajectory_refs)
        stride = max(1, int(stride))
        with tempfile.TemporaryDirectory(prefix="aevom-traj-") as tmp:
            top = md.load_topology(self._topology_file(topology_ref, tmp))
            atom_indices = top.select(selection) if selection else None
            n_atoms = top.n_atoms if atom_indices is None else len(atom_indices)
            for ref in refs:
                path = os.path.join(tmp, f"{ref}.{_trajectory_format(ref)}")
                self._download_to_file(ref, path)
                try:
                    _check_trajectory_memory(-(-_frame_count(path) // stride), n_atoms, selection, stride)
                    chunk = md.load(path, top=top, stride=stride, atom_indices=atom_indices)
                finally:
                    os.remove(path)
                yield chunk
