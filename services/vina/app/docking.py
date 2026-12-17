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

"""Autodock Vina execution wrapper.

This module provides functions to execute Vina docking and parse results.
Supports both CPU (vina) and GPU (Uni-Dock) execution modes.
"""

import logging
import os
import re
import signal
import subprocess
import tempfile
import threading
import time
import json
import resource
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .ad4_maps import (
    Ad4WaterMaps,
    AutoGridError,
    classify_hydrated_waters,
    generate_ad4_maps,
)
from .models import DockingPose

DEFAULT_SEED = 42
SCORING_FUNCTIONS = ("vina", "vinardo", "ad4")
SEARCH_MODES = ("fast", "balance", "detail")

logger = logging.getLogger(__name__)

# #region agent log
DEBUG_LOG_PATH = os.environ.get("DEBUG_LOG_PATH", "/app/debug_logs/debug.log")


def _debug_log(hypothesis_id: str, location: str, message: str, data: dict):
    """Write debug log entry to NDJSON file."""
    try:
        mem_mb = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        )  # KB to MB on Linux
        entry = {
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": {**data, "memory_mb": round(mem_mb, 2)},
            "timestamp": int(time.time() * 1000),
        }
        with open(DEBUG_LOG_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


# #endregion

# =============================================================================
# Docking Safety Limits
# =============================================================================

# Limit docking complexity to prevent OOM
# Based on testing: Imatinib (68 atoms, 14 torsions) + PGK1 (3854 atoms) at exhaust=32
# completes in 61s with ~100MB memory. This is complexity score ~1.7M.
# Set limits above tested values but below catastrophic levels.
#
# NOTE: Meeko assigns more torsions than RDKit's CalcNumRotatableBonds
# (e.g. amide bonds, ring-substituent bonds).  Uni-Dock handles up to
# ~40 torsions without issues; allow 40 here to avoid false rejections
# for training-data ligands.
MAX_RECEPTOR_ATOMS = 100_000  # Max atoms in receptor PDBQT (large assemblies)
MAX_LIGAND_ATOMS = 200  # Max atoms in ligand PDBQT
MAX_LIGAND_TORSIONS = 40  # Max torsions (BRANCH keywords, not same as rotatable bonds)
MAX_SEARCH_VOLUME = 125000  # Max search box volume (50^3)
MAX_COMPLEXITY_SCORE = 15_000_000  # receptor_atoms * ligand_torsions * exhaustiveness


class DockingValidationError(Exception):
    """Raised when docking parameters exceed safe limits."""

    pass


def validate_docking_params(
    receptor_pdbqt: str,
    ligand_pdbqt: str,
    size: Tuple[float, float, float],
    exhaustiveness: int,
    *,
    flex_pdbqt: Optional[str] = None,
) -> dict:
    """Validate docking parameters and calculate complexity score.

    Args:
        receptor_pdbqt: Receptor in PDBQT format.
        ligand_pdbqt: Ligand in PDBQT format.
        size: Search box dimensions.
        exhaustiveness: Search thoroughness.
        flex_pdbqt: Optional flexible receptor side-chain PDBQT whose torsions
            count toward the search degrees of freedom.

    Returns:
        Dict with validation results.

    Raises:
        DockingValidationError: If parameters exceed safe limits.
    """
    receptor_atoms = receptor_pdbqt.count("\nATOM") + receptor_pdbqt.count("\nHETATM")
    if receptor_pdbqt.startswith(("ATOM", "HETATM")):
        receptor_atoms += 1
    ligand_atoms = ligand_pdbqt.count("\nATOM") + ligand_pdbqt.count("\nHETATM")
    if ligand_pdbqt.startswith(("ATOM", "HETATM")):
        ligand_atoms += 1
    ligand_torsions = ligand_pdbqt.count("BRANCH")  # Each BRANCH = one torsion
    flex_torsions = flex_pdbqt.count("BRANCH") if flex_pdbqt else 0
    total_torsions = ligand_torsions + flex_torsions
    search_volume = size[0] * size[1] * size[2]

    # Complexity score: higher = more memory/time intensive
    complexity_score = receptor_atoms * max(total_torsions, 1) * exhaustiveness

    validation = {
        "receptor_atoms": receptor_atoms,
        "ligand_atoms": ligand_atoms,
        "ligand_torsions": ligand_torsions,
        "flex_torsions": flex_torsions,
        "total_torsions": total_torsions,
        "search_volume": search_volume,
        "exhaustiveness": exhaustiveness,
        "complexity_score": complexity_score,
        "warnings": [],
    }

    # Check limits
    if receptor_atoms > MAX_RECEPTOR_ATOMS:
        raise DockingValidationError(
            f"Receptor too large: {receptor_atoms} atoms > {MAX_RECEPTOR_ATOMS} limit. "
            "Consider using a smaller binding pocket or removing distant residues."
        )

    if ligand_atoms > MAX_LIGAND_ATOMS:
        raise DockingValidationError(
            f"Ligand too large: {ligand_atoms} atoms > {MAX_LIGAND_ATOMS} limit. "
            "This ligand is too complex for safe docking."
        )

    if total_torsions > MAX_LIGAND_TORSIONS:
        raise DockingValidationError(
            f"Total active torsions too high: {total_torsions} "
            f"(ligand={ligand_torsions}, flex={flex_torsions}) > {MAX_LIGAND_TORSIONS} limit. "
            "Consider using a more rigid ligand or fewer flexible side chains."
        )

    if search_volume > MAX_SEARCH_VOLUME:
        raise DockingValidationError(
            f"Search box too large: {search_volume:.0f} Å³ > {MAX_SEARCH_VOLUME} limit. "
            "Consider using a smaller search box focused on the binding site."
        )

    if complexity_score > MAX_COMPLEXITY_SCORE:
        raise DockingValidationError(
            f"Docking too complex: score={complexity_score} > {MAX_COMPLEXITY_SCORE} limit. "
            f"(receptor={receptor_atoms}, torsions={ligand_torsions}, exhaust={exhaustiveness}). "
            "Try reducing exhaustiveness or using a simpler ligand."
        )

    # Warnings for borderline cases
    if receptor_atoms > 7500:
        validation["warnings"].append(
            f"Large receptor ({receptor_atoms} atoms) may be slow"
        )
    if ligand_torsions > 10:
        validation["warnings"].append(
            f"Flexible ligand ({ligand_torsions} torsions) may be slow"
        )
    if complexity_score > 300000:
        validation["warnings"].append(
            f"High complexity ({complexity_score}) may take several minutes"
        )

    # #region agent log
    _debug_log(
        "F",
        "docking.py:validate_docking_params",
        "Docking validation complete",
        {
            "receptor_atoms": receptor_atoms,
            "ligand_atoms": ligand_atoms,
            "ligand_torsions": ligand_torsions,
            "search_volume": search_volume,
            "complexity_score": complexity_score,
            "exhaustiveness": exhaustiveness,
            "warnings": validation["warnings"],
        },
    )
    # #endregion

    return validation


# Which docking engine this process uses, and how it is chosen.
#
# `AEVOM_DOCKING_ENGINE` names the engine directly, in the same vocabulary the
# `/info` endpoint already reports through `gpu_backend`:
#
#   unidock   Uni-Dock, CUDA-native, needs a GPU and the binary from the
#             Dockerfile's `gpu-final` target.
#   vina      AutoDock Vina on the CPU, which every image carries.
#
# `VINA_GPU` is the old name and still works. It is misleading: Vina-GPU 2.1
# was removed in Feb 2026 (it crashed during OpenCL kernel compilation) and
# replaced by Uni-Dock, but the variable kept its name, so `VINA_GPU=true` has
# since meant "use Uni-Dock" and there is no Vina-GPU to enable. Reading it
# warns and the warning says what to set instead.
DOCKING_ENGINES = ("unidock", "vina")
_LEGACY_GPU_VARIABLE = "VINA_GPU"
_ENGINE_VARIABLE = "AEVOM_DOCKING_ENGINE"


def resolve_docking_engine(environ: Optional[dict] = None) -> Tuple[str, Optional[str]]:
    """Pick the docking engine from the environment.

    Precedence is the explicit name, then the deprecated boolean, then CPU Vina
    -- which is the default this has always had, so nothing changes for a
    deployment that sets neither.

    Args:
        environ: Environment to read. Defaults to the process environment.

    Returns:
        ``(engine, warning)``. The warning is a line worth logging once, for a
        deployment still using the old variable or setting an unknown engine.
    """
    env = os.environ if environ is None else environ

    requested = (env.get(_ENGINE_VARIABLE) or "").strip().lower()
    if requested:
        if requested in DOCKING_ENGINES:
            return requested, None
        return "vina", (
            f"{_ENGINE_VARIABLE}={requested!r} is not one of "
            f"{', '.join(DOCKING_ENGINES)}; falling back to CPU Vina."
        )

    legacy = env.get(_LEGACY_GPU_VARIABLE)
    if legacy is not None:
        engine = "unidock" if legacy.strip().lower() == "true" else "vina"
        return engine, (
            f"{_LEGACY_GPU_VARIABLE} is deprecated and names an engine that no "
            f"longer exists: Vina-GPU 2.1 was replaced by Uni-Dock in Feb 2026, "
            f"so {_LEGACY_GPU_VARIABLE}={legacy!r} selects {engine!r}. Set "
            f"{_ENGINE_VARIABLE}={engine} instead."
        )

    return "vina", None


_NVIDIA_SMI_TIMEOUT_S = float(os.environ.get("AEVOM_NVIDIA_SMI_TIMEOUT_S", "20"))
_NVIDIA_SMI_ATTEMPTS = int(os.environ.get("AEVOM_NVIDIA_SMI_ATTEMPTS", "3"))


def check_gpu_available(
    *,
    timeout: float = _NVIDIA_SMI_TIMEOUT_S,
    attempts: int = _NVIDIA_SMI_ATTEMPTS,
    run=subprocess.run,
    sleep=time.sleep,
) -> bool:
    """Check if an NVIDIA GPU is available via ``nvidia-smi -L``.

    Uni-Dock is CUDA-native, so nvidia-smi is a sufficient check (unlike
    OpenCL-based Vina-GPU 2.1 which also needed ICD loader verification).

    Uses ``nvidia-smi -L`` (device list only) rather than bare ``nvidia-smi``
    and retries on ``subprocess.TimeoutExpired``: on 8-GPU training service
    nodes where 8 Vina workers start simultaneously, concurrent full
    ``nvidia-smi`` queries contend on driver locks and previously exceeded a
    5s single-attempt timeout, causing workers to silently fall back to CPU
    Vina. Missing binary or clean non-zero exit returns ``False`` immediately
    without retrying.

    Returns:
        True if nvidia-smi succeeds and lists at least one GPU.
    """
    max_attempts = max(1, attempts)
    for attempt in range(max_attempts):
        try:
            result = run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                timeout=timeout,
            )
            if result.returncode != 0:
                return False
            stdout = result.stdout or b""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            return bool(stdout.strip())
        except FileNotFoundError:
            return False
        except subprocess.TimeoutExpired:
            if attempt + 1 < max_attempts:
                sleep(0.5 * (attempt + 1))
                continue
            return False
    return False


def verify_docking_engine(
    engine: str,
    unidock_binary: str,
    exists=os.path.exists,
    has_gpu=check_gpu_available,
) -> Tuple[str, Optional[str]]:
    """Downgrade to CPU Vina if the requested engine cannot actually run.

    `AEVOM_DOCKING_ENGINE=unidock` only works on the Dockerfile's `gpu-final`
    image; the CPU image carries no `unidock` binary. Without this check the
    mismatch surfaces as a per-request exec failure deep in a docking call,
    which reads like a docking problem rather than a configuration one.

    The GPU is checked too. A search goes through `--gpu_batch`, which fails
    with `cudaErrorNoDevice` when the container was started without one, so a
    GPU image run without `--gpus` would otherwise fail every docking call.

    Falling back rather than refusing to start, for the same reason an unknown
    engine falls back: CPU Vina is in every image, so the service can always do
    something useful, and a hard failure at import would take the whole service
    down over a value someone can fix in a `.env`.

    Args:
        engine: The engine `resolve_docking_engine` chose.
        unidock_binary: Path the Uni-Dock binary is expected at.
        exists: Existence predicate, injectable for tests.
        has_gpu: GPU presence check, injectable for tests.

    Returns:
        ``(engine, warning)``, the engine downgraded to ``vina`` when Uni-Dock
        was asked for and either its binary or a GPU is absent.
    """
    if engine != "unidock":
        return engine, None
    if not exists(unidock_binary):
        return "vina", (
            f"{_ENGINE_VARIABLE}=unidock was requested but no Uni-Dock binary "
            f"exists at {unidock_binary}; falling back to CPU Vina. This image was "
            f"built from the Dockerfile's cpu-final target -- bring the stack up "
            f"with docker-compose.gpu.yml to get one that carries it."
        )
    if not has_gpu():
        return "vina", (
            f"{_ENGINE_VARIABLE}=unidock was requested but nvidia-smi finds no "
            f"GPU; falling back to CPU Vina. Start the container with GPU access "
            f"(docker-compose.gpu.yml, or vina.gpu.enabled in the Helm values)."
        )
    return engine, None


# Uni-Dock configuration, used when the resolved engine is `unidock`. Read
# before the engine is settled, because whether the binary exists is part of
# settling it.
UNIDOCK_BINARY = os.environ.get("UNIDOCK_BINARY", "/usr/local/bin/unidock")
UNIDOCK_SEARCH_MODE = os.environ.get("UNIDOCK_SEARCH_MODE", "balance")

# An override of that preset for the single-ligand path, empty by default so
# the two paths agree.
#
# The two used to be deliberately different: this one sent `--exhaustiveness`
# because a preset measured seven times slower on the CACHE #7 controls for no
# improvement worth having. That measurement was taken against `--ligand`,
# which never reached the GPU, so what it compared was two CPU searches.
# Re-measured through `--gpu_batch` on an RTX PRO 6000, docking 3ert:
#
#   --exhaustiveness 32    50 s   -10.02
#   --search_mode balance   1.6 s  -9.80
#
# So a GPU search always sends a preset, and this variable exists only to make
# it a different one from the ensemble path's.
UNIDOCK_SINGLE_SEARCH_MODE = os.environ.get("UNIDOCK_SINGLE_SEARCH_MODE", "")
GPU_SEARCH_MODE = UNIDOCK_SINGLE_SEARCH_MODE or UNIDOCK_SEARCH_MODE

_REQUESTED_ENGINE, _engine_warning = resolve_docking_engine()
DOCKING_ENGINE, _install_warning = verify_docking_engine(
    _REQUESTED_ENGINE, UNIDOCK_BINARY
)

# Why these are collected rather than logged where they are produced: this
# module is imported by main.py *above* its `logging.basicConfig` call, so a
# `logger.warning` here goes out through logging's last-resort handler --
# unformatted, unfiltered, and easy to lose in uvicorn's own startup noise.
# They are emitted by `log_engine_status` once the service is up and logging
# is configured.
ENGINE_NOTICES: Tuple[str, ...] = tuple(
    notice for notice in (_engine_warning, _install_warning) if notice
)

# Whether CPU Vina is running because someone asked for it, or because what
# they asked for was not there. Only the second is worth a warning.
ENGINE_DOWNGRADED = DOCKING_ENGINE != _REQUESTED_ENGINE


def engine_status() -> str:
    """One line naming the engine in use, for a log or a status endpoint.

    Stated on every start, including the uneventful one. A service that says
    nothing when it falls back to CPU is the obvious failure; a service that
    says nothing *at all* is the same failure in the case that looks fine,
    and it is the case that actually happened -- a box with two GPUs and a
    Uni-Dock image available quietly ran CPU Vina for a whole campaign
    because nothing ever named the engine.
    """
    if DOCKING_ENGINE == "unidock":
        return f"Docking engine: Uni-Dock (GPU), binary at {UNIDOCK_BINARY}"
    return (
        f"Docking engine: AutoDock Vina (CPU), binary {VINA_BINARY!r}. "
        f"Set {_ENGINE_VARIABLE}=unidock on a GPU image for Uni-Dock."
    )


def log_engine_status(log: Optional[logging.Logger] = None) -> None:
    """Announce the engine, and anything that had to be downgraded to get it."""
    target = log or logger
    target.info(engine_status())
    for notice in ENGINE_NOTICES:
        target.warning(notice)

# Kept as the boolean the rest of this service branches on. The name is the old
# one and the meaning is "Uni-Dock", which is exactly the confusion above; it
# stays until the call sites are renamed, so that this change is a rename of the
# *configuration* and not a behaviour change.
VINA_GPU_ENABLED = DOCKING_ENGINE == "unidock"
VINA_BINARY = os.environ.get("VINA_BINARY", "vina")

# What to do with the pose that was handed in.
#
# ``search``  global search, ignoring the input coordinates -- the docking
#             everything in this service did before.
# ``local``   ``--local_only``: minimise from the input pose and keep it.
# ``score``   ``--score_only``: score the input pose, changing nothing.
#
# The two pose-preserving modes exist for candidates that already have a
# meaningful pose -- a constrained-embedding result, a crystal ligand, a
# scaffold hop off a known binder -- where a global search would throw away the
# very thing being asked about.
SCORE_MODES = ("search", "local", "score")


def get_vina_version() -> Tuple[str, bool]:
    """Get Vina/Uni-Dock version and check if GPU is available.

    Returns:
        Tuple of (version_string, gpu_available).
    """
    try:
        # Use the Uni-Dock binary for version check when GPU mode is enabled
        binary = UNIDOCK_BINARY if VINA_GPU_ENABLED else VINA_BINARY
        result = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )

        version = "unknown"
        if result.returncode == 0:
            # Parse version from output
            output = result.stdout + result.stderr
            version_match = re.search(r"(\d+\.\d+\.?\d*)", output)
            if version_match:
                version = version_match.group(1)

        # Check if GPU docking will actually work
        gpu_available = False
        if VINA_GPU_ENABLED:
            gpu_available = check_gpu_available()

        return version, gpu_available

    except Exception as e:
        logger.error(f"Failed to get Vina version: {e}")
        return "unknown", False


def _mode_arguments(
    score_mode: str,
    exhaustiveness: int,
    num_modes: int,
    energy_range: float,
    output_path: Path,
    search_mode: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> List[str]:
    """The arguments that differ between the three modes.

    ``--score_only`` refuses ``--out``: it does not move the ligand, so there is
    nothing to write, and Vina treats being asked as a usage error.

    ``output_dir`` is for Uni-Dock's batch mode, which writes
    ``<ligand stem>_out.pdbqt`` into a directory and takes ``--dir`` in place of
    ``--out``. Only a search has a batch form, so the other modes ignore it.

    ``search_mode`` is Uni-Dock's own thoroughness preset (fast, balance,
    detail), which sets exhaustiveness and the MC step count together. It
    replaces ``--exhaustiveness`` rather than joining it, since passing both
    leaves which one wins up to Uni-Dock's parser. See
    ``UNIDOCK_SINGLE_SEARCH_MODE`` for why a GPU search always sends one.
    """
    if score_mode == "score":
        return ["--score_only"]
    if score_mode == "local":
        return ["--local_only", "--out", str(output_path)]
    destination = (
        ["--dir", str(output_dir)] if output_dir else ["--out", str(output_path)]
    )
    thoroughness = (
        ["--search_mode", search_mode]
        if search_mode
        else ["--exhaustiveness", str(exhaustiveness)]
    )
    return (
        thoroughness
        + ["--num_modes", str(num_modes), "--energy_range", str(energy_range)]
        + destination
    )


# "Estimated Free Energy of Binding   : -9.371 (kcal/mol) [=(1)+(2)+(3)-(4)]"
BINDING_ENERGY_PATTERN = re.compile(
    r"Estimated Free Energy of Binding\s*:\s*([-\d.]+)", re.IGNORECASE
)


_POSE_KEEP_PREFIXES = (
    "ATOM",
    "HETATM",
    "ROOT",
    "ENDROOT",
    "BRANCH",
    "ENDBRANCH",
    "TORSDOF",
    "TER",
)
_MEEKO_REMARK_PREFIXES = (
    "REMARK SMILES",
    "REMARK H PARENT",
)


def _has_water_pseudo_atoms(pdbqt: str) -> bool:
    """Return True if the PDBQT contains AutoDock hydrated-docking ``W`` atoms."""
    for line in pdbqt.splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 78:
            if line[76:79].strip().upper() == "W":
                return True
    return False


def _extract_pose_sections(
    block: str, *, include_meeko_remarks: bool = True
) -> Tuple[str, Optional[str], list[dict]]:
    """Split one Vina MODEL block into ligand PDBQT, flex side-chain PDBQT, and W waters.

    When ``include_meeko_remarks=True``, preserves Meeko ``REMARK SMILES`` /
    ``REMARK SMILES IDX`` / ``REMARK H PARENT`` header lines on the ligand PDBQT
    so ``poses.pose_to_sdf`` can reconstruct exact chemistry and bond orders for
    every microstate and hydrated ligand.
    """
    ligand_lines: list[str] = []
    flex_lines: list[str] = []
    retained_waters: list[dict] = []
    in_flex = False

    for line in block.splitlines():
        if line.startswith("BEGIN_RES"):
            in_flex = True
            flex_lines.append(line)
            continue
        if in_flex:
            flex_lines.append(line)
            if line.startswith("END_RES"):
                in_flex = False
            continue
        if include_meeko_remarks and line.startswith(_MEEKO_REMARK_PREFIXES):
            ligand_lines.append(line)
        elif line.startswith(_POSE_KEEP_PREFIXES):
            ligand_lines.append(line)
            if line.startswith(("ATOM", "HETATM")) and len(line) >= 78:
                if line[76:79].strip().upper() == "W":
                    try:
                        retained_waters.append({
                            "name": line[12:16].strip() or "W",
                            "x": round(float(line[30:38]), 3),
                            "y": round(float(line[38:46]), 3),
                            "z": round(float(line[46:54]), 3),
                        })
                    except (ValueError, IndexError):
                        pass

    ligand_pdbqt = "\n".join(ligand_lines)
    flex_pdbqt = "\n".join(flex_lines) if flex_lines else None
    return ligand_pdbqt, flex_pdbqt, retained_waters


def _classify_pose_waters(
    poses: List[DockingPose],
    map_prefix: Optional[Path],
) -> None:
    """Filter raw hydrated ``W`` pseudo-atoms into retained vs displaced waters in-place."""
    if not poses or map_prefix is None:
        return
    if not any(p.retained_waters for p in poses):
        return
    w_map = Path(f"{map_prefix}.W.map")
    if not w_map.exists():
        return
    try:
        water_maps = Ad4WaterMaps(map_prefix)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load AD4 water maps for post-docking classification: %s", exc)
        return
    for pose in poses:
        if not pose.retained_waters:
            continue
        retained, displaced = classify_hydrated_waters(
            pose.pdbqt,
            pose.retained_waters,
            water_maps,
        )
        pose.retained_waters = retained
        pose.displaced_waters_count = displaced


def parse_scored_pose(stdout: str, pose_pdbqt: str) -> List[DockingPose]:
    """Build the single pose that ``--local_only`` or ``--score_only`` produces.

    Neither mode writes the ``REMARK VINA RESULT`` line that
    :func:`parse_vina_output` reads -- ``--local_only``'s output file carries only
    the SMILES remarks and the coordinates, and ``--score_only`` writes no file at
    all. Both print the energy to stdout, so that is where it is read from.

    The RMSD columns are zero by construction: they measure the distance to the
    best mode of a search, and there is no search here.
    """
    match = BINDING_ENERGY_PATTERN.search(stdout)
    if match is None:
        return []

    ligand_pdbqt, flex_pdbqt, retained_waters = _extract_pose_sections(
        pose_pdbqt, include_meeko_remarks=False
    )
    if not ligand_pdbqt.strip():
        return []

    return [
        DockingPose(
            rank=1,
            affinity=float(match.group(1)),
            rmsd_lb=0.0,
            rmsd_ub=0.0,
            pdbqt=ligand_pdbqt,
            flex_pdbqt=flex_pdbqt,
            retained_waters=retained_waters,
        )
    ]


def run_docking(
    receptor_pdbqt: str,
    ligand_pdbqt: str,
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    exhaustiveness: int = 32,
    num_modes: int = 9,
    energy_range: float = 3.0,
    score_mode: str = "search",
    *,
    flex_pdbqt: Optional[str] = None,
    scoring: str = "vina",
    hydrate: bool = False,
    seed: int = DEFAULT_SEED,
    search_mode: Optional[str] = None,
) -> Tuple[bool, List[DockingPose], Optional[float], int, bool, Optional[str]]:
    """Execute Vina docking and return results.

    Args:
        receptor_pdbqt: Receptor structure in PDBQT format.
        ligand_pdbqt: Ligand structure in PDBQT format.
        center: (x, y, z) coordinates of search box center.
        size: (x, y, z) dimensions of search box.
        exhaustiveness: Search thoroughness (1-64). CPU searches only; a GPU
            search uses ``search_mode`` or :data:`GPU_SEARCH_MODE` instead.
        num_modes: Maximum number of poses to return.
        energy_range: Energy range for poses (kcal/mol).
        score_mode: One of :data:`SCORE_MODES`. ``local`` and ``score`` keep the
            input pose and run on the CPU even with Uni-Dock configured, since
            Uni-Dock implements them only in its single-ligand (CPU) mode.
        flex_pdbqt: Optional flexible side-chain PDBQT passed via ``--flex``.
        scoring: ``'vina'``, ``'vinardo'``, or ``'ad4'``.
        hydrate: When True, synthesize ``W.map`` for AD4 hydrated docking.
        seed: Explicit random seed passed via ``--seed`` (0 disables seeding).
        search_mode: Optional Uni-Dock GPU preset ('fast', 'balance', 'detail').

    Returns:
        Tuple of:
            - success: bool
            - poses: List[DockingPose]
            - best_affinity: Optional[float]
            - execution_time_ms: int
            - gpu_used: bool, whether the docking ran on the GPU, which
              is narrower than whether Uni-Dock is the configured engine
            - error: Optional[str]
    """
    start_time = time.time()

    if score_mode not in SCORE_MODES:
        return (
            False,
            [],
            None,
            0,
            False,
            f"Unknown score_mode {score_mode!r}; expected one of {', '.join(SCORE_MODES)}",
        )
    if scoring not in SCORING_FUNCTIONS:
        return (
            False,
            [],
            None,
            0,
            False,
            f"Unknown scoring function {scoring!r}; expected one of {', '.join(SCORING_FUNCTIONS)}",
        )
    if search_mode is not None and search_mode not in SEARCH_MODES:
        return (
            False,
            [],
            None,
            0,
            False,
            f"Unknown search_mode {search_mode!r}; expected one of {', '.join(SEARCH_MODES)}",
        )
    has_w_atoms = _has_water_pseudo_atoms(ligand_pdbqt)
    if (hydrate or has_w_atoms) and scoring != "ad4":
        return (
            False,
            [],
            None,
            0,
            False,
            "Hydrated docking (W pseudo-atoms) requires scoring='ad4' with AutoGrid4 maps; "
            f"got scoring={scoring!r}.",
        )

    # AD4 grid maps and --flex side-chain docking run via CPU Vina 1.2.5 so both
    # CPU and GPU images produce identical, verified AD4/flex outputs without
    # Uni-Dock GPU grid or flex limitations.
    requires_cpu_vina = (scoring == "ad4") or bool(flex_pdbqt) or hydrate or has_w_atoms
    use_gpu = VINA_GPU_ENABLED and not requires_cpu_vina
    gpu_search = use_gpu and score_mode == "search"

    # Validate docking parameters before proceeding
    try:
        # No search means no search space to be thorough about, so the
        # complexity bound -- which bounds search cost -- is scored at the floor.
        validation = validate_docking_params(
            receptor_pdbqt,
            ligand_pdbqt,
            size,
            exhaustiveness if score_mode == "search" else 1,
            flex_pdbqt=flex_pdbqt,
        )
        for warning in validation.get("warnings", []):
            logger.warning(f"Docking warning: {warning}")
    except DockingValidationError as e:
        logger.error(f"Docking validation failed: {e}")
        return False, [], None, 0, gpu_search, str(e)

    # #region agent log
    receptor_atoms = validation["receptor_atoms"]
    ligand_atoms = validation["ligand_atoms"]
    ligand_torsions = validation["ligand_torsions"]
    receptor_size_kb = len(receptor_pdbqt) / 1024
    ligand_size_kb = len(ligand_pdbqt) / 1024
    search_volume = validation["search_volume"]
    complexity_score = validation["complexity_score"]
    _debug_log(
        "A",
        "docking.py:run_docking:entry",
        "Starting docking",
        {
            "receptor_atoms": receptor_atoms,
            "receptor_size_kb": round(receptor_size_kb, 2),
            "ligand_atoms": ligand_atoms,
            "ligand_size_kb": round(ligand_size_kb, 2),
            "ligand_torsions": ligand_torsions,
            "search_volume": search_volume,
            "complexity_score": complexity_score,
            "exhaustiveness": exhaustiveness,
            "center": list(center),
            "size": list(size),
            "scoring": scoring,
            "hydrate": hydrate,
            "seed": seed,
        },
    )
    # #endregion

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Write input files
            receptor_path = tmpdir_path / "receptor.pdbqt"
            ligand_path = tmpdir_path / "ligand.pdbqt"
            output_path = tmpdir_path / "output.pdbqt"

            receptor_path.write_text(receptor_pdbqt)
            ligand_path.write_text(ligand_pdbqt)

            flex_path: Optional[Path] = None
            if flex_pdbqt and flex_pdbqt.strip():
                flex_path = tmpdir_path / "flex.pdbqt"
                flex_path.write_text(flex_pdbqt)

            output_dir = tmpdir_path / "output_poses"
            output_dir.mkdir()

            seed_args = ["--seed", str(int(seed))] if (seed is not None and int(seed) > 0) else []
            flex_args = ["--flex", str(flex_path)] if flex_path else []

            map_prefix: Optional[Path] = None
            if scoring == "ad4":
                try:
                    map_prefix, _types = generate_ad4_maps(
                        receptor_pdbqt=receptor_pdbqt,
                        center=center,
                        size=size,
                        ligand_pdbqts=[ligand_pdbqt],
                        workdir=tmpdir_path / "ad4_maps",
                        flex_pdbqt=flex_pdbqt,
                        hydrate=hydrate or has_w_atoms,
                    )
                except AutoGridError as exc:
                    execution_time_ms = int((time.time() - start_time) * 1000)
                    return False, [], None, execution_time_ms, False, str(exc)

                cmd = (
                    [
                        VINA_BINARY,
                        "--scoring",
                        "ad4",
                        "--maps",
                        str(map_prefix),
                    ]
                    + flex_args
                    + ["--ligand", str(ligand_path)]
                    + seed_args
                    + _mode_arguments(
                        score_mode,
                        exhaustiveness,
                        num_modes,
                        energy_range,
                        output_path,
                        search_mode=None,
                        output_dir=None,
                    )
                )
            else:
                box = [
                    "--center_x",
                    str(center[0]),
                    "--center_y",
                    str(center[1]),
                    "--center_z",
                    str(center[2]),
                    "--size_x",
                    str(size[0]),
                    "--size_y",
                    str(size[1]),
                    "--size_z",
                    str(size[2]),
                ]
                effective_search_mode = (search_mode or GPU_SEARCH_MODE) if gpu_search else None
                scoring_args = ["--scoring", scoring] if (use_gpu or scoring != "vina") else []
                cmd = (
                    [
                        UNIDOCK_BINARY if use_gpu else VINA_BINARY,
                        "--receptor",
                        str(receptor_path),
                    ]
                    + flex_args
                    + [
                        "--gpu_batch" if gpu_search else "--ligand",
                        str(ligand_path),
                    ]
                    + box
                    + scoring_args
                    + seed_args
                    + _mode_arguments(
                        score_mode,
                        exhaustiveness,
                        num_modes,
                        energy_range,
                        output_path,
                        search_mode=effective_search_mode,
                        output_dir=output_dir if gpu_search else None,
                    )
                )
            if gpu_search:
                output_path = output_dir / f"{ligand_path.stem}_out.pdbqt"

            backend = (
                "Uni-Dock (GPU)"
                if gpu_search
                else "Uni-Dock (CPU)" if use_gpu else "Vina (CPU)"
            )
            logger.info(f"Running {backend} in {score_mode} mode ({scoring}): {' '.join(cmd)}")

            # #region agent log
            _debug_log(
                "A",
                "docking.py:run_docking:before_subprocess",
                "Before docking subprocess",
                {
                    "cmd": cmd,
                    "gpu_mode": VINA_GPU_ENABLED,
                    "receptor_file_size": receptor_path.stat().st_size,
                    "ligand_file_size": ligand_path.stat().st_size,
                },
            )
            # #endregion

            # Execute docking
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,  # 10 minute timeout for complex docking
            )

            execution_time_ms = int((time.time() - start_time) * 1000)

            # #region agent log
            _debug_log(
                "A",
                "docking.py:run_docking:after_subprocess",
                "After Vina subprocess",
                {
                    "returncode": result.returncode,
                    "execution_time_ms": execution_time_ms,
                    "stdout_lines": len(result.stdout.split("\n"))
                    if result.stdout
                    else 0,
                    "stderr_lines": len(result.stderr.split("\n"))
                    if result.stderr
                    else 0,
                },
            )
            # #endregion

            # Check for errors
            if result.returncode != 0:
                error_msg = result.stderr or result.stdout or "Unknown Vina error"
                logger.error(f"Vina failed: {error_msg}")
                # #region agent log
                _debug_log(
                    "A",
                    "docking.py:run_docking:error",
                    "Vina error",
                    {
                        "returncode": result.returncode,
                        "stderr": result.stderr[:500] if result.stderr else None,
                        "stdout": result.stdout[:500] if result.stdout else None,
                    },
                )
                # #endregion
                return False, [], None, execution_time_ms, gpu_search, error_msg

            if score_mode == "search":
                if not output_path.exists():
                    return (
                        False,
                        [],
                        None,
                        execution_time_ms,
                        gpu_search,
                        "No output file generated",
                    )
                poses = parse_vina_output(output_path.read_text())
                failure = "No poses found in output"
            else:
                # --score_only writes nothing, so the pose that comes back is the
                # one that went in; --local_only writes the minimised pose but no
                # REMARK VINA RESULT, so the affinity comes off stdout either way.
                moved = output_path.read_text() if output_path.exists() else ligand_pdbqt
                poses = parse_scored_pose(result.stdout, moved)
                failure = (
                    "Vina reported no binding energy; the pose may lie outside the box"
                )

            if not poses:
                return False, [], None, execution_time_ms, gpu_search, failure

            if map_prefix is not None and (hydrate or has_w_atoms):
                _classify_pose_waters(poses, map_prefix)

            best_affinity = poses[0].affinity

            logger.info(
                f"Docking complete ({score_mode}): {len(poses)} poses, "
                f"best affinity: {best_affinity:.2f} kcal/mol, "
                f"time: {execution_time_ms}ms"
            )

            return True, poses, best_affinity, execution_time_ms, gpu_search, None

    except subprocess.TimeoutExpired:
        execution_time_ms = int((time.time() - start_time) * 1000)
        return (
            False,
            [],
            None,
            execution_time_ms,
            gpu_search,
            "Docking timed out (>10 minutes)",
        )
    except FileNotFoundError:
        execution_time_ms = int((time.time() - start_time) * 1000)
        binary = UNIDOCK_BINARY if use_gpu else VINA_BINARY
        return (
            False,
            [],
            None,
            execution_time_ms,
            False,
            f"Docking binary not found: {binary}",
        )
    except Exception as e:
        execution_time_ms = int((time.time() - start_time) * 1000)
        logger.exception("Docking failed")
        return False, [], None, execution_time_ms, gpu_search, str(e)


def parse_vina_output(pdbqt_content: str) -> List[DockingPose]:
    """Parse Vina output PDBQT file containing multiple poses.

    Vina outputs multiple MODELs, each with a REMARK containing:
    - REMARK VINA RESULT:    -7.2      0.000      0.000

    Preserves Meeko SMILES remarks (``REMARK SMILES``, ``REMARK SMILES IDX``,
    ``REMARK H PARENT``), separates ``BEGIN_RES ... END_RES`` moved flexible
    side-chain blocks into ``pose.flex_pdbqt``, and extracts hydrated-docking
    ``W`` pseudo-atoms into ``pose.retained_waters``.

    Args:
        pdbqt_content: Content of Vina output PDBQT file.

    Returns:
        List of DockingPose objects sorted by affinity.
    """
    poses = []

    # Split by MODEL
    models = re.split(r"\nMODEL\s+\d+\s*\n", "\n" + pdbqt_content)

    for model in models:
        if not model.strip():
            continue

        # Look for REMARK VINA RESULT line
        result_match = re.search(
            r"REMARK VINA RESULT:\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", model
        )

        if result_match:
            affinity = float(result_match.group(1))
            rmsd_lb = float(result_match.group(2))
            rmsd_ub = float(result_match.group(3))

            pose_pdbqt, flex_pdbqt, retained_waters = _extract_pose_sections(model)
            if pose_pdbqt.strip():
                poses.append(
                    DockingPose(
                        rank=len(poses) + 1,
                        affinity=affinity,
                        rmsd_lb=rmsd_lb,
                        rmsd_ub=rmsd_ub,
                        pdbqt=pose_pdbqt,
                        flex_pdbqt=flex_pdbqt,
                        retained_waters=retained_waters,
                    )
                )

    # If no MODEL delimiters, try parsing as single pose
    if not poses:
        result_match = re.search(
            r"REMARK VINA RESULT:\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", pdbqt_content
        )

        if result_match:
            affinity = float(result_match.group(1))
            rmsd_lb = float(result_match.group(2))
            rmsd_ub = float(result_match.group(3))

            pose_pdbqt, flex_pdbqt, retained_waters = _extract_pose_sections(pdbqt_content)
            if pose_pdbqt.strip():
                poses.append(
                    DockingPose(
                        rank=1,
                        affinity=affinity,
                        rmsd_lb=rmsd_lb,
                        rmsd_ub=rmsd_ub,
                        pdbqt=pose_pdbqt,
                        flex_pdbqt=flex_pdbqt,
                        retained_waters=retained_waters,
                    )
                )

    # Sort by affinity (most negative first)
    poses.sort(key=lambda p: p.affinity)

    # Update ranks after sorting
    for i, pose in enumerate(poses):
        pose.rank = i + 1

    return poses


def run_docking_python_api(
    receptor_pdbqt: str,
    ligand_pdbqt: str,
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    exhaustiveness: int = 32,
    num_modes: int = 9,
    energy_range: float = 3.0,
) -> Tuple[bool, List[DockingPose], Optional[float], int, bool, Optional[str]]:
    """Execute Vina docking using Python API (alternative to CLI).

    This uses the vina Python package directly instead of calling the binary.
    May be more reliable in some containerized environments.

    Args:
        Same as run_docking()

    Returns:
        Same as run_docking()
    """
    start_time = time.time()

    try:
        from vina import Vina

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Write input files
            receptor_path = tmpdir_path / "receptor.pdbqt"
            ligand_path = tmpdir_path / "ligand.pdbqt"
            output_path = tmpdir_path / "output.pdbqt"

            receptor_path.write_text(receptor_pdbqt)
            ligand_path.write_text(ligand_pdbqt)

            # Initialize Vina
            v = Vina(sf_name="vina")

            # Set receptor
            v.set_receptor(str(receptor_path))

            # Set ligand
            v.set_ligand_from_file(str(ligand_path))

            # Set search box
            v.compute_vina_maps(
                center=list(center),
                box_size=list(size),
            )

            # Run docking
            v.dock(
                exhaustiveness=exhaustiveness,
                n_poses=num_modes,
            )

            # Write output
            v.write_poses(str(output_path), n_poses=num_modes)

            execution_time_ms = int((time.time() - start_time) * 1000)

            # Parse output
            output_content = output_path.read_text()
            poses = parse_vina_output(output_content)

            if not poses:
                return False, [], None, execution_time_ms, False, "No poses found"

            best_affinity = poses[0].affinity if poses else None

            logger.info(
                f"Docking (Python API) complete: {len(poses)} poses, "
                f"best affinity: {best_affinity:.2f} kcal/mol"
            )

            return True, poses, best_affinity, execution_time_ms, False, None

    except ImportError:
        execution_time_ms = int((time.time() - start_time) * 1000)
        return (
            False,
            [],
            None,
            execution_time_ms,
            False,
            "Vina Python package not available",
        )
    except Exception as e:
        execution_time_ms = int((time.time() - start_time) * 1000)
        logger.exception("Docking (Python API) failed")
        return False, [], None, execution_time_ms, False, str(e)


# Angstroms. Measured on an RTX PRO 6000 in November 2026 by bisection: a cubic
# box of 30.0 A docks and 30.5 A is refused by the GPU with
# "Total grid points (571787) exceeds GPU buffer limit (MAX_NUM_OF_GRID_POINT=531441)".
# 531441 is 81 cubed, and 80 intervals at Uni-Dock's 0.375 A spacing is exactly
# 30.0 A, so this is the buffer rather than a heuristic. It was 35.0 here, which
# let a caller through to a CUDA error message instead of a refusal naming the
# limit -- and on a library that is one failure per compound.
UNIDOCK_MAX_BOX_DIMENSION = 30.0


def run_rigid_batch_docking(
    receptor_pdbqt: str,
    ligand_pdbqts: List[str],
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    exhaustiveness: int = 32,
    num_modes: int = 1,
    energy_range: float = 3.0,
    *,
    flex_pdbqt: Optional[str] = None,
    scoring: str = "vina",
    hydrate: bool = False,
    seed: int = DEFAULT_SEED,
    search_mode: Optional[str] = None,
) -> Tuple[bool, List[DockingPose], Optional[float], int, bool, int, Optional[str]]:
    """Dock an ensemble of rigid conformers and return the best result.

    Each ligand PDBQT should have ``TORSDOF 0`` (no rotatable bonds).

    GPU path (Uni-Dock): writes all conformers to a ``conformers/``
    directory, creates a single ``ligand_index.txt``, and makes one
    ``unidock`` call with ``--ligand_index`` + ``--dir``.  Uni-Dock
    handles its own internal dynamic batching.

    CPU path (Vina): uses ``--batch`` with the conformer files listed
    directly on the command line.

    Args:
        receptor_pdbqt: Receptor in PDBQT format.
        ligand_pdbqts: List of rigid ligand PDBQTs (one per conformer).
        center: (x, y, z) search box center.
        size: (x, y, z) search box dimensions.
        exhaustiveness: Search thoroughness.
        num_modes: Poses per conformer (typically 1 for rigid ensemble).
        energy_range: Energy range for poses.
        flex_pdbqt: Optional flexible receptor side-chain PDBQT.
        scoring: 'vina', 'vinardo', or 'ad4'.
        hydrate: When True, synthesize W.map for AD4 hydrated docking.
        seed: Explicit random seed (0 = random).
        search_mode: Uni-Dock GPU preset ('fast', 'balance', 'detail').

    Returns:
        Tuple of (success, poses, best_affinity, exec_time_ms, gpu_used,
        best_conformer_idx, error).
    """
    start_time = time.time()

    if not ligand_pdbqts:
        return False, [], None, 0, False, 0, "No conformer PDBQTs provided"

    has_w_atoms = any(_has_water_pseudo_atoms(p) for p in ligand_pdbqts)
    if (hydrate or has_w_atoms) and scoring != "ad4":
        return (
            False,
            [],
            None,
            0,
            False,
            0,
            f"Hydrated docking (W pseudo-atoms) requires scoring='ad4'; got {scoring!r}",
        )

    requires_cpu_vina = (scoring == "ad4") or bool(flex_pdbqt) or hydrate or has_w_atoms
    use_gpu = VINA_GPU_ENABLED and not requires_cpu_vina

    if use_gpu:
        for dim_name, dim_val in zip(("x", "y", "z"), size):
            if dim_val > UNIDOCK_MAX_BOX_DIMENSION:
                return (
                    False,
                    [],
                    None,
                    0,
                    True,
                    0,
                    f"Uni-Dock search box size_{dim_name}={dim_val:.1f} A exceeds "
                    f"{UNIDOCK_MAX_BOX_DIMENSION:.0f} A limit. Use a smaller box "
                    "focused on the binding site.",
                )

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            receptor_path = tmpdir_path / "receptor.pdbqt"
            receptor_path.write_text(receptor_pdbqt)

            flex_path: Optional[Path] = None
            if flex_pdbqt and flex_pdbqt.strip():
                flex_path = tmpdir_path / "flex.pdbqt"
                flex_path.write_text(flex_pdbqt)

            conformer_dir = tmpdir_path / "conformers"
            conformer_dir.mkdir()
            output_dir = tmpdir_path / "output_poses"
            output_dir.mkdir()

            for i, pdbqt in enumerate(ligand_pdbqts):
                (conformer_dir / f"molecule_conf_{i + 1:03d}.pdbqt").write_text(pdbqt)

            conformer_files = sorted(conformer_dir.glob("*.pdbqt"))
            seed_args = ["--seed", str(int(seed))] if (seed is not None and int(seed) > 0) else []
            flex_args = ["--flex", str(flex_path)] if flex_path else []

            map_prefix: Optional[Path] = None
            if scoring == "ad4":
                try:
                    map_prefix, _types = generate_ad4_maps(
                        receptor_pdbqt=receptor_pdbqt,
                        center=center,
                        size=size,
                        ligand_pdbqts=ligand_pdbqts,
                        workdir=tmpdir_path / "ad4_maps",
                        flex_pdbqt=flex_pdbqt,
                        hydrate=hydrate or has_w_atoms,
                    )
                except AutoGridError as exc:
                    execution_time_ms = int((time.time() - start_time) * 1000)
                    return False, [], None, execution_time_ms, False, 0, str(exc)

                cmd = (
                    [VINA_BINARY, "--scoring", "ad4", "--maps", str(map_prefix)]
                    + flex_args
                    + ["--batch"]
                    + [str(f) for f in conformer_files]
                    + seed_args
                    + [
                        "--exhaustiveness",
                        str(exhaustiveness),
                        "--num_modes",
                        str(num_modes),
                        "--energy_range",
                        str(energy_range),
                        "--dir",
                        str(output_dir),
                    ]
                )
            elif use_gpu:
                index_path = tmpdir_path / "ligand_index.txt"
                index_path.write_text("\n".join(str(f) for f in conformer_files) + "\n")
                effective_search_mode = search_mode or UNIDOCK_SEARCH_MODE
                cmd = (
                    [
                        UNIDOCK_BINARY,
                        "--receptor",
                        str(receptor_path),
                        "--ligand_index",
                        str(index_path),
                        "--center_x",
                        str(center[0]),
                        "--center_y",
                        str(center[1]),
                        "--center_z",
                        str(center[2]),
                        "--size_x",
                        str(size[0]),
                        "--size_y",
                        str(size[1]),
                        "--size_z",
                        str(size[2]),
                        "--dir",
                        str(output_dir),
                        "--search_mode",
                        effective_search_mode,
                        "--scoring",
                        scoring,
                        "--num_modes",
                        str(num_modes),
                    ]
                    + seed_args
                )
            else:
                scoring_args = ["--scoring", scoring] if scoring != "vina" else []
                cmd = (
                    [
                        VINA_BINARY,
                        "--receptor",
                        str(receptor_path),
                    ]
                    + flex_args
                    + ["--batch"]
                    + [str(f) for f in conformer_files]
                    + scoring_args
                    + seed_args
                    + [
                        "--center_x",
                        str(center[0]),
                        "--center_y",
                        str(center[1]),
                        "--center_z",
                        str(center[2]),
                        "--size_x",
                        str(size[0]),
                        "--size_y",
                        str(size[1]),
                        "--size_z",
                        str(size[2]),
                        "--exhaustiveness",
                        str(exhaustiveness),
                        "--num_modes",
                        str(num_modes),
                        "--energy_range",
                        str(energy_range),
                        "--dir",
                        str(output_dir),
                    ]
                )

            logger.info(
                f"Running rigid ensemble docking: {len(ligand_pdbqts)} conformers, "
                f"backend={'Uni-Dock' if use_gpu else 'Vina'}, scoring={scoring}"
            )

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,
            )

            execution_time_ms = int((time.time() - start_time) * 1000)

            if result.returncode != 0:
                error_msg = result.stderr or result.stdout or "Unknown docking error"
                logger.error(f"Ensemble docking failed: {error_msg}")
                return (
                    False,
                    [],
                    None,
                    execution_time_ms,
                    use_gpu,
                    0,
                    error_msg,
                )

            best_affinity: Optional[float] = None
            best_pose: Optional[DockingPose] = None
            best_conf_idx = 0

            for i, conf_file in enumerate(conformer_files):
                out_path = output_dir / (conf_file.stem + "_out.pdbqt")
                if not out_path.exists():
                    continue

                poses = parse_vina_output(out_path.read_text())
                if poses and (
                    best_affinity is None or poses[0].affinity < best_affinity
                ):
                    best_affinity = poses[0].affinity
                    best_pose = poses[0]
                    best_conf_idx = i

            if best_pose is None:
                return (
                    False,
                    [],
                    None,
                    execution_time_ms,
                    use_gpu,
                    0,
                    "No poses found across conformer ensemble",
                )

            best_pose.rank = 1
            if map_prefix is not None and (hydrate or has_w_atoms):
                _classify_pose_waters([best_pose], map_prefix)

            logger.info(
                f"Rigid ensemble docking complete: best affinity {best_affinity:.2f} kcal/mol "
                f"from conformer {best_conf_idx + 1}/{len(ligand_pdbqts)}, "
                f"time={execution_time_ms}ms"
            )

            return (
                True,
                [best_pose],
                best_affinity,
                execution_time_ms,
                use_gpu,
                best_conf_idx,
                None,
            )

    except subprocess.TimeoutExpired:
        execution_time_ms = int((time.time() - start_time) * 1000)
        return (
            False,
            [],
            None,
            execution_time_ms,
            use_gpu,
            0,
            "Ensemble docking timed out (>10 minutes)",
        )
    except FileNotFoundError:
        execution_time_ms = int((time.time() - start_time) * 1000)
        binary = UNIDOCK_BINARY if use_gpu else VINA_BINARY
        return (
            False,
            [],
            None,
            execution_time_ms,
            False,
            0,
            f"Docking binary not found: {binary}",
        )
    except Exception as e:
        execution_time_ms = int((time.time() - start_time) * 1000)
        logger.exception("Rigid ensemble docking failed")
        return False, [], None, execution_time_ms, VINA_GPU_ENABLED, 0, str(e)


#: Ligands per Uni-Dock invocation. Uni-Dock does its own dynamic batching on
#: the GPU, but the index file and the output directory are read back in one
#: pass, so a very large batch makes one slow step out of what should be
#: several observable ones. Overridable for a machine with more VRAM.
UNIDOCK_LIBRARY_CHUNK = int(os.environ.get("UNIDOCK_LIBRARY_CHUNK", "64"))


class DockingCancelledError(Exception):
    """Raised when the calling HTTP client disconnects mid-docking."""


def _resolve_cpu_threads() -> int:
    """Determine CPU thread budget for CPU AutoDock Vina invocations.

    Respects ``VINA_CPU_THREADS`` if explicitly configured; otherwise reads
    container cgroup v2/v1 CPU quota (preventing host-core oversubscription
    inside Kubernetes pods) and falls back to ``os.cpu_count()``.
    """
    env_val = os.environ.get("VINA_CPU_THREADS", "").strip()
    if env_val:
        try:
            parsed = int(env_val)
            if parsed > 0:
                return parsed
        except ValueError:
            logger.warning("Ignoring invalid VINA_CPU_THREADS=%r", env_val)

    host_cpus = max(1, os.cpu_count() or 1)
    # cgroup v2: "<quota> <period>" or "max <period>"
    try:
        cpu_max = Path("/sys/fs/cgroup/cpu.max").read_text().strip().split()
        if len(cpu_max) == 2 and cpu_max[0] != "max":
            quota = int(cpu_max[0])
            period = int(cpu_max[1])
            if quota > 0 and period > 0:
                return max(1, min(host_cpus, quota // period))
    except (OSError, ValueError):
        pass

    # cgroup v1 fallback
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip())
        if quota > 0 and period > 0:
            return max(1, min(host_cpus, quota // period))
    except (OSError, ValueError):
        pass

    return host_cpus


def _terminate_process_group(proc: subprocess.Popen) -> None:
    """Gracefully terminate, then force-kill, a process group started with start_new_session."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=2.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def _run_batch_subprocess(
    cmd: List[str],
    *,
    timeout: int,
    cancel_event: Optional[threading.Event] = None,
) -> subprocess.CompletedProcess:
    """Run a batch docking command with timeout and optional client-disconnect cancellation.

    When ``cancel_event`` is None, delegates directly to ``subprocess.run`` so
    unit tests that mock ``subprocess.run`` continue to intercept invocations.
    """
    if cancel_event is None:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    if cancel_event.is_set():
        raise DockingCancelledError("client disconnected before engine start")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    stdout_chunks: List[str] = []
    stderr_chunks: List[str] = []

    def _drain(pipe, sink: List[str]) -> None:
        try:
            sink.append(pipe.read())
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    deadline = time.monotonic() + float(timeout)
    try:
        while True:
            if cancel_event.is_set():
                logger.warning("Client disconnected; terminating Vina subprocess pid=%s", proc.pid)
                _terminate_process_group(proc)
                raise DockingCancelledError("client disconnected")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning("Vina subprocess pid=%s exceeded timeout=%ss; terminating", proc.pid, timeout)
                _terminate_process_group(proc)
                raise subprocess.TimeoutExpired(
                    cmd,
                    timeout,
                    output="".join(stdout_chunks),
                    stderr="".join(stderr_chunks),
                )
            try:
                proc.wait(timeout=min(0.25, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc.poll() is None:
            _terminate_process_group(proc)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    return subprocess.CompletedProcess(
        args=cmd,
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout="".join(stdout_chunks),
        stderr="".join(stderr_chunks),
    )


def run_library_batch_docking(
    receptor_pdbqt: str,
    ligands: List[Tuple[str, str]],
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    exhaustiveness: int = 32,
    num_modes: int = 1,
    energy_range: float = 3.0,
    timeout: int = 3600,
    *,
    flex_pdbqt: Optional[str] = None,
    scoring: str = "vina",
    hydrate: bool = False,
    seed: int = DEFAULT_SEED,
    search_mode: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[Dict[str, List[DockingPose]], Dict[str, str], int, bool]:
    """Dock many *different* ligands against one receptor in one engine call.

    The distinction from :func:`run_rigid_batch_docking` is the whole point.
    That function batches the conformers of a single ligand and collapses them
    to the one best pose; this batches a library and keeps every ligand's
    result separately.

    ``ligands`` is ``(name, pdbqt)`` pairs. Names are used for the per-ligand
    filenames and are what the results come back keyed on, so they must be
    unique and filesystem-safe; the caller is closer to the library's own
    identifiers than this is.

    When ``scoring == "ad4"`` (including ``hydrate=True``), AutoGrid4 maps are
    generated **once** for the receptor across the union of all ligand atom
    types and reused across every chunk.

    Returns ``(poses_by_name, errors_by_name, execution_time_ms, gpu_used)``.
    """
    start_time = time.time()
    poses_by_name: Dict[str, List[DockingPose]] = {}
    errors_by_name: Dict[str, str] = {}

    if not ligands:
        return {}, {}, 0, False

    has_w_atoms = any(_has_water_pseudo_atoms(pdbqt) for _, pdbqt in ligands)
    if (hydrate or has_w_atoms) and scoring != "ad4":
        msg = f"Hydrated docking (W pseudo-atoms) requires scoring='ad4'; got {scoring!r}"
        for name, _ in ligands:
            errors_by_name[name] = msg
        return {}, errors_by_name, 0, False

    requires_cpu_vina = (scoring == "ad4") or bool(flex_pdbqt) or hydrate or has_w_atoms
    use_gpu = VINA_GPU_ENABLED and not requires_cpu_vina

    if use_gpu:
        for dim_name, dim_val in zip(("x", "y", "z"), size):
            if dim_val > UNIDOCK_MAX_BOX_DIMENSION:
                for name, _ in ligands:
                    errors_by_name[name] = (
                        f"Uni-Dock search box size_{dim_name}={dim_val:.1f} A exceeds "
                        f"{UNIDOCK_MAX_BOX_DIMENSION:.0f} A limit. Use a smaller box "
                        "focused on the binding site."
                    )
                return {}, errors_by_name, 0, True

    chunk = max(1, UNIDOCK_LIBRARY_CHUNK)
    with tempfile.TemporaryDirectory() as shared_tmp:
        shared_path = Path(shared_tmp)
        map_prefix: Optional[Path] = None
        if scoring == "ad4":
            try:
                map_prefix, _types = generate_ad4_maps(
                    receptor_pdbqt=receptor_pdbqt,
                    center=center,
                    size=size,
                    ligand_pdbqts=[pdbqt for _, pdbqt in ligands],
                    workdir=shared_path / "ad4_maps",
                    flex_pdbqt=flex_pdbqt,
                    hydrate=hydrate or has_w_atoms,
                )
            except AutoGridError as exc:
                for name, _ in ligands:
                    errors_by_name[name] = str(exc)
                return {}, errors_by_name, int((time.time() - start_time) * 1000), False

        for offset in range(0, len(ligands), chunk):
            if cancel_event is not None and cancel_event.is_set():
                for name, _ in ligands[offset:]:
                    errors_by_name.setdefault(name, "docking cancelled (client disconnected)")
                break
            batch = ligands[offset:offset + chunk]
            try:
                _dock_one_batch(
                    receptor_pdbqt, batch, center, size, exhaustiveness, num_modes,
                    energy_range, timeout, poses_by_name, errors_by_name,
                    use_gpu=use_gpu,
                    flex_pdbqt=flex_pdbqt,
                    scoring=scoring,
                    map_prefix=map_prefix,
                    seed=seed,
                    search_mode=search_mode,
                    cancel_event=cancel_event,
                )
            except DockingCancelledError:
                for name, _ in ligands[offset:]:
                    errors_by_name.setdefault(name, "docking cancelled (client disconnected)")
                break
            except subprocess.TimeoutExpired:
                for name, _ in batch:
                    errors_by_name.setdefault(
                        name, f"docking timed out after {timeout}s"
                    )
            except Exception as exc:  # noqa: BLE001 - one bad chunk must not lose the rest
                logger.exception("Library batch docking failed")
                for name, _ in batch:
                    errors_by_name.setdefault(name, f"{type(exc).__name__}: {exc}")

    execution_time_ms = int((time.time() - start_time) * 1000)
    logger.info(
        "Library batch docking complete: %d docked, %d failed, %d ligand(s) in "
        "%d chunk(s), time=%dms, backend=%s, scoring=%s",
        len(poses_by_name), len(errors_by_name), len(ligands),
        (len(ligands) + chunk - 1) // chunk, execution_time_ms,
        "Uni-Dock" if use_gpu else "Vina", scoring,
    )
    return poses_by_name, errors_by_name, execution_time_ms, use_gpu


def _dock_one_batch(
    receptor_pdbqt: str,
    batch: List[Tuple[str, str]],
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    exhaustiveness: int,
    num_modes: int,
    energy_range: float,
    timeout: int,
    poses_by_name: Dict[str, List[DockingPose]],
    errors_by_name: Dict[str, str],
    *,
    use_gpu: Optional[bool] = None,
    flex_pdbqt: Optional[str] = None,
    scoring: str = "vina",
    map_prefix: Optional[Path] = None,
    seed: int = DEFAULT_SEED,
    search_mode: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """One engine invocation over one chunk of the library."""
    if use_gpu is None:
        use_gpu = VINA_GPU_ENABLED and scoring != "ad4" and not flex_pdbqt
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        receptor_path = tmpdir_path / "receptor.pdbqt"
        receptor_path.write_text(receptor_pdbqt)

        flex_path: Optional[Path] = None
        if flex_pdbqt and flex_pdbqt.strip():
            flex_path = tmpdir_path / "flex.pdbqt"
            flex_path.write_text(flex_pdbqt)

        ligand_dir = tmpdir_path / "ligands"
        ligand_dir.mkdir()
        output_dir = tmpdir_path / "output_poses"
        output_dir.mkdir()

        # The stem is how a result is matched back to its ligand, so it is
        # generated here rather than taken from the name: a library's own
        # identifiers are not guaranteed to be distinct as filenames.
        stems: Dict[str, str] = {}
        paths: List[Path] = []
        for index, (name, pdbqt) in enumerate(batch):
            stem = f"lig_{index:05d}"
            stems[stem] = name
            path = ligand_dir / f"{stem}.pdbqt"
            path.write_text(pdbqt)
            paths.append(path)

        seed_args = ["--seed", str(int(seed))] if (seed is not None and int(seed) > 0) else []
        flex_args = ["--flex", str(flex_path)] if flex_path else []
        cpu_args = ["--cpu", str(_resolve_cpu_threads())]

        if scoring == "ad4":
            if map_prefix is None:
                raise AutoGridError("AD4 maps were not generated before batch docking")
            cmd = (
                [VINA_BINARY, "--scoring", "ad4", "--maps", str(map_prefix)]
                + flex_args
                + ["--batch"]
                + [str(p) for p in paths]
                + seed_args
                + cpu_args
                + [
                    "--exhaustiveness", str(exhaustiveness),
                    "--num_modes", str(num_modes),
                    "--energy_range", str(energy_range),
                    "--dir", str(output_dir),
                ]
            )
        elif use_gpu:
            index_path = tmpdir_path / "ligand_index.txt"
            index_path.write_text("\n".join(str(p) for p in paths) + "\n")
            effective_search_mode = search_mode or UNIDOCK_SEARCH_MODE
            cmd = (
                [
                    UNIDOCK_BINARY,
                    "--receptor", str(receptor_path),
                    "--ligand_index", str(index_path),
                    "--center_x", str(center[0]),
                    "--center_y", str(center[1]),
                    "--center_z", str(center[2]),
                    "--size_x", str(size[0]),
                    "--size_y", str(size[1]),
                    "--size_z", str(size[2]),
                    "--dir", str(output_dir),
                    "--search_mode", effective_search_mode,
                    "--scoring", scoring,
                    "--num_modes", str(num_modes),
                ]
                + seed_args
            )
        else:
            scoring_args = ["--scoring", scoring] if scoring != "vina" else []
            cmd = (
                [VINA_BINARY, "--receptor", str(receptor_path)]
                + flex_args
                + ["--batch"]
                + [str(p) for p in paths]
                + scoring_args
                + seed_args
                + cpu_args
                + [
                    "--center_x", str(center[0]),
                    "--center_y", str(center[1]),
                    "--center_z", str(center[2]),
                    "--size_x", str(size[0]),
                    "--size_y", str(size[1]),
                    "--size_z", str(size[2]),
                    "--exhaustiveness", str(exhaustiveness),
                    "--num_modes", str(num_modes),
                    "--energy_range", str(energy_range),
                    "--dir", str(output_dir),
                ]
            )

        logger.info(
            "Docking %d ligand(s) in one %s call (%s)",
            len(batch), "Uni-Dock" if use_gpu else "Vina", scoring,
        )
        result = _run_batch_subprocess(cmd, timeout=timeout, cancel_event=cancel_event)

        if result.returncode != 0:
            message = (result.stderr or result.stdout or "unknown error").strip()
            # Not fatal for the batch: Uni-Dock exits non-zero when some
            # ligands fail and still writes output for the ones that worked,
            # so the output directory is read either way and only the ligands
            # with nothing in it are recorded as failures.
            logger.warning("Batch exited %d: %s", result.returncode, message[:400])

        for stem, name in stems.items():
            out_path = output_dir / f"{stem}_out.pdbqt"
            if not out_path.exists():
                errors_by_name[name] = (
                    (result.stderr or result.stdout or "no output was written").strip()[:300]
                    if result.returncode != 0
                    else "the engine wrote no pose for this ligand"
                )
                continue
            poses = parse_vina_output(out_path.read_text())
            if not poses:
                errors_by_name[name] = "the engine's output held no pose"
                continue
            poses = poses[:num_modes]
            if map_prefix is not None and any(p.retained_waters for p in poses):
                _classify_pose_waters(poses, map_prefix)
            poses_by_name[name] = poses
