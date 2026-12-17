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

"""AutoDock4 affinity map generation and hydrated W.map synthesis.

AutoDock Vina 1.2.5 supports AutoDock4 scoring (``--scoring ad4``) and
Forli & Olson (2012) hydrated docking (Meeko ``MoleculePreparation(hydrate=True)``
attaching spherical ``W`` water pseudo-atoms to polar ligand atoms). Both
require precomputed AutoGrid4 affinity maps (``--maps <prefix>``) instead of
``--receptor``, and hydrated docking additionally needs a ``<prefix>.W.map``
synthesized from ``OA.map`` (water oxygen acceptor + steric wall) and
``HD.map`` (water polar hydrogen donor).
"""

from __future__ import annotations

import logging
import math
import os
import subprocess
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

AUTOGRID_BINARY = os.environ.get("AUTOGRID_BINARY", "autogrid4")
AD4_PARAMETERS_FILE = os.environ.get(
    "AD4_PARAMETERS_FILE", "/usr/local/share/autogrid/AD4_parameters.dat"
)
DEFAULT_GRID_SPACING = 0.375
DEFAULT_WATER_WEIGHT = 0.60

# Standard AutoDock4 atom types known to autogrid4. Unknown or pseudo types
# (notably "W", which is synthesized post-hoc from OA.map and HD.map) must not
# be passed to autogrid4's ligand_types directive.
KNOWN_AD4_TYPES = frozenset({
    "A", "Br", "BR", "C", "Ca", "CA", "Cl", "CL", "F", "Fe", "FE",
    "H", "HD", "HS", "I", "Mg", "MG", "Mn", "MN", "N", "NA", "NS",
    "O", "OA", "OS", "P", "S", "SA", "Si", "Zn", "ZN",
})
# AutoGrid4 is case-sensitive for two-letter element types (Cl, Br, Zn, Fe, Mg, Ca, Mn).
_AD4_CANONICAL_CASE = {
    "CL": "Cl",
    "BR": "Br",
    "ZN": "Zn",
    "FE": "Fe",
    "MG": "Mg",
    "CA": "Ca",
    "MN": "Mn",
    "SI": "Si",
}


class AutoGridError(RuntimeError):
    """Raised when AutoGrid4 map generation or W.map synthesis fails."""


_AD4_TYPE_REMAP = {
    "O": "OA",
}


def canonicalize_ad4_type(raw_type: str) -> str:
    """Normalize an AutoDock atom type string to AutoGrid4's expected case."""
    cleaned = raw_type.strip()
    if not cleaned:
        return ""
    upper = cleaned.upper()
    if upper in _AD4_TYPE_REMAP:
        return _AD4_TYPE_REMAP[upper]
    if upper in _AD4_CANONICAL_CASE:
        return _AD4_CANONICAL_CASE[upper]
    return cleaned


def _sanitize_pdbqt_for_autogrid(pdbqt: str) -> str:
    """Rewrite OpenBabel types absent from AD4_parameters.dat (e.g. bare ``O`` -> ``OA``)."""
    out: list[str] = []
    for line in pdbqt.splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 78:
            raw = line[76:79].strip()
            mapped = canonicalize_ad4_type(raw)
            if mapped and mapped != raw:
                line = f"{line[:76]} {mapped:<2s}{line[79:]}"
        out.append(line)
    return "\n".join(out) + ("\n" if pdbqt.endswith("\n") else "")


def extract_pdbqt_atom_types(pdbqt: str, *, exclude_water_pseudo: bool = True) -> list[str]:
    """Return sorted distinct AutoDock atom types present in a PDBQT string."""
    found: set[str] = set()
    for line in pdbqt.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        raw = line[76:79].strip() if len(line) >= 77 else ""
        if not raw:
            parts = line.split()
            raw = parts[-1] if parts else ""
        atom_type = canonicalize_ad4_type(raw)
        if not atom_type:
            continue
        if exclude_water_pseudo and atom_type.upper() == "W":
            continue
        if atom_type in KNOWN_AD4_TYPES:
            found.add(atom_type)
    return sorted(found)


def compute_grid_npts(
    size: Tuple[float, float, float],
    spacing: float = DEFAULT_GRID_SPACING,
    *,
    max_npts: int = 126,
) -> Tuple[int, int, int]:
    """Convert Angstrom box sizes to AutoGrid4 even voxel counts (npts).

    AutoGrid4 requires even integer ``npts`` along each axis (producing
    ``npts + 1`` grid points). At 0.375 A spacing, a 30.0 A box produces
    80 voxels (81 grid points).
    """
    npts: list[int] = []
    for dim in size:
        raw = max(4, int(math.ceil(float(dim) / float(spacing))))
        if raw % 2 == 1:
            raw += 1
        npts.append(min(raw, max_npts))
    return (npts[0], npts[1], npts[2])


def build_gpf_string(
    receptor_filename: str,
    center: Tuple[float, float, float],
    npts: Tuple[int, int, int],
    ligand_types: Sequence[str],
    receptor_types: Sequence[str],
    *,
    spacing: float = DEFAULT_GRID_SPACING,
    parameter_file: Optional[str] = None,
) -> str:
    """Build an AutoGrid4 Grid Parameter File (.gpf) string."""
    prefix = Path(receptor_filename).stem
    rec_types = sorted({canonicalize_ad4_type(t) for t in receptor_types if t})
    lig_types = sorted({canonicalize_ad4_type(t) for t in ligand_types if t})
    if not rec_types:
        rec_types = ["A", "C", "HD", "N", "NA", "OA", "SA"]
    if not lig_types:
        lig_types = ["A", "C", "HD", "N", "NA", "OA", "SA"]

    lines: list[str] = []
    if parameter_file and Path(parameter_file).exists():
        lines.append(f"parameter_file {parameter_file}")
    lines.extend([
        f"npts {npts[0]} {npts[1]} {npts[2]}",
        f"gridfld {prefix}.maps.fld",
        f"spacing {spacing:.3f}",
        f"receptor_types {' '.join(rec_types)}",
        f"ligand_types {' '.join(lig_types)}",
        f"receptor {receptor_filename}",
        f"gridcenter {center[0]:.3f} {center[1]:.3f} {center[2]:.3f}",
        "smooth 0.5",
    ])
    for atom_type in lig_types:
        lines.append(f"map {prefix}.{atom_type}.map")
    lines.extend([
        f"elecmap {prefix}.e.map",
        f"dsolvmap {prefix}.d.map",
        "dielectric -0.1465",
    ])
    return "\n".join(lines) + "\n"


def synthesize_water_map(
    oa_map_path: Path,
    hd_map_path: Path,
    w_map_path: Path,
    *,
    weight: float = DEFAULT_WATER_WEIGHT,
    entropy: float = 0.0,
) -> Path:
    """Synthesize an AutoDock hydrated-docking ``W.map`` from ``OA.map`` and ``HD.map``.

    Implements the Forli & Olson (2012, J. Med. Chem. 55, 623) spherical
    displaceable-water potential (``BEST`` mode, matching ``WaterMapBuilder`` /
    ``mapwater.py``):
    - Whenever ``OA > 0`` or ``HD > 0`` (steric overlap with receptor atoms),
      the discrete water is **displaced** into bulk solvent rather than
      incurring a hard steric clash, so ``W = entropy`` (default ``0.0``).
    - Otherwise (``OA <= 0`` and ``HD <= 0``), the water fits in the pocket and
      scores ``weight * min(OA, HD)``.

    Preserves the exact 6-line AutoGrid4 ASCII map header required by Vina.
    """
    oa_lines = oa_map_path.read_text().splitlines()
    hd_lines = hd_map_path.read_text().splitlines()
    if len(oa_lines) < 7 or len(hd_lines) < 7:
        raise AutoGridError("OA.map or HD.map is truncated; cannot synthesize W.map")

    header_oa = oa_lines[:6]
    header_hd = hd_lines[:6]
    if header_oa != header_hd:
        raise AutoGridError("OA.map and HD.map headers differ; cannot synthesize W.map")

    oa_vals = np.fromiter((float(x) for x in oa_lines[6:] if x.strip()), dtype=np.float64)
    hd_vals = np.fromiter((float(x) for x in hd_lines[6:] if x.strip()), dtype=np.float64)
    if oa_vals.shape != hd_vals.shape or oa_vals.size == 0:
        raise AutoGridError(
            f"OA.map ({oa_vals.size} pts) and HD.map ({hd_vals.size} pts) size mismatch"
        )

    # Vectorized Forli & Olson displaceable spherical water grid potential.
    displaced = (oa_vals > 0.0) | (hd_vals > 0.0)
    w_vals = np.where(displaced, float(entropy), float(weight) * np.minimum(oa_vals, hd_vals))

    with w_map_path.open("w", encoding="utf-8") as fh:
        for hline in header_oa:
            fh.write(hline + "\n")
        for val in w_vals:
            if val == 0.0:
                fh.write("0.000\n")
            else:
                fh.write(f"{val:.3f}\n")

    return w_map_path


class Ad4WaterMaps:
    """Loaded ``OA``, ``HD``, and ``W`` AutoGrid4 maps for post-docking water classification."""

    def __init__(self, map_prefix: Path) -> None:
        self.oa, self.origin, self.spacing = self._load_map(Path(f"{map_prefix}.OA.map"))
        self.hd, _, _ = self._load_map(Path(f"{map_prefix}.HD.map"))
        self.w, _, _ = self._load_map(Path(f"{map_prefix}.W.map"))

    @staticmethod
    def _load_map(map_path: Path) -> Tuple[np.ndarray, Tuple[float, float, float], float]:
        lines = map_path.read_text(encoding="utf-8").splitlines()
        spacing = float(lines[3].split()[1])
        nx, ny, nz = (int(v) + 1 for v in lines[4].split()[1:4])
        cx, cy, cz = (float(v) for v in lines[5].split()[1:4])
        origin = (
            cx - ((nx - 1) / 2.0) * spacing,
            cy - ((ny - 1) / 2.0) * spacing,
            cz - ((nz - 1) / 2.0) * spacing,
        )
        vals = np.fromiter((float(x) for x in lines[6:] if x.strip()), dtype=np.float64)
        # AutoGrid4 writes x fastest, then y, then z.
        return vals.reshape((nz, ny, nx)), origin, spacing

    def sample(self, grid: np.ndarray, xyz: Tuple[float, float, float]) -> Optional[float]:
        """Trilinearly interpolate ``grid`` at Cartesian ``xyz`` (None if outside grid)."""
        fx = (xyz[0] - self.origin[0]) / self.spacing
        fy = (xyz[1] - self.origin[1]) / self.spacing
        fz = (xyz[2] - self.origin[2]) / self.spacing
        nz, ny, nx = grid.shape
        if fx < 0.0 or fy < 0.0 or fz < 0.0 or fx >= nx - 1 or fy >= ny - 1 or fz >= nz - 1:
            return None
        ix, iy, iz = int(fx), int(fy), int(fz)
        dx, dy, dz = fx - ix, fy - iy, fz - iz
        c00 = grid[iz, iy, ix] * (1.0 - dx) + grid[iz, iy, ix + 1] * dx
        c10 = grid[iz, iy + 1, ix] * (1.0 - dx) + grid[iz, iy + 1, ix + 1] * dx
        c01 = grid[iz + 1, iy, ix] * (1.0 - dx) + grid[iz + 1, iy, ix + 1] * dx
        c11 = grid[iz + 1, iy + 1, ix] * (1.0 - dx) + grid[iz + 1, iy + 1, ix + 1] * dx
        c0 = c00 * (1.0 - dy) + c10 * dy
        c1 = c01 * (1.0 - dy) + c11 * dy
        return float(c0 * (1.0 - dz) + c1 * dz)


def classify_hydrated_waters(
    pose_pdbqt: str,
    raw_waters: Sequence[dict],
    water_maps: Ad4WaterMaps,
    *,
    energy_cutoff: float = -0.30,
    strong_cutoff: float = -0.50,
    ligand_clash_dist: float = 2.2,
    dedup_dist: float = 1.8,
) -> Tuple[list[dict], int]:
    """Separate retained bridging ``W`` waters from displaced/bulk waters (Forli & Olson ``dry.py``).

    A ``W`` pseudo-atom is **displaced** when:
    - it overlaps the receptor (``OA > 0`` or ``HD > 0``) or lies outside the grid,
    - it sterically clashes with a ligand heavy atom (``< ligand_clash_dist`` A),
    - its ``W.map`` affinity is weaker than ``energy_cutoff`` (bulk/non-bridging), or
    - it overlaps a stronger retained water within ``dedup_dist`` A.

    Returns ``(retained_waters, displaced_count)`` where each retained entry is
    annotated with ``w_energy_kcal_mol`` and ``strength`` (``"strong"`` or
    ``"moderate"``).
    """
    if not raw_waters:
        return [], 0

    lig_heavy: list[Tuple[float, float, float]] = []
    for line in pose_pdbqt.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atype = line[76:79].strip() if len(line) >= 77 else ""
        if atype.upper() in ("W", "H", "HD"):
            continue
        try:
            lig_heavy.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except ValueError:
            continue

    candidates: list[dict] = []
    displaced = 0
    for w in raw_waters:
        xyz = (float(w["x"]), float(w["y"]), float(w["z"]))
        oa_e = water_maps.sample(water_maps.oa, xyz)
        hd_e = water_maps.sample(water_maps.hd, xyz)
        w_e = water_maps.sample(water_maps.w, xyz)
        if oa_e is None or hd_e is None or w_e is None or oa_e > 0.0 or hd_e > 0.0:
            displaced += 1
            continue
        if lig_heavy and min(math.dist(xyz, lh) for lh in lig_heavy) < ligand_clash_dist:
            displaced += 1
            continue
        if w_e > energy_cutoff:
            displaced += 1
            continue
        candidates.append({
            **w,
            "w_energy_kcal_mol": round(w_e, 3),
            "strength": "strong" if w_e <= strong_cutoff else "moderate",
        })

    # Deduplicate overlapping favorable W sites (keep most favorable energy).
    candidates.sort(key=lambda item: item["w_energy_kcal_mol"])
    retained: list[dict] = []
    for cand in candidates:
        c_xyz = (cand["x"], cand["y"], cand["z"])
        if any(math.dist(c_xyz, (k["x"], k["y"], k["z"])) < dedup_dist for k in retained):
            displaced += 1
            continue
        retained.append(cand)
    return retained, displaced


def _register_water_in_fld(fld_path: Path, prefix: str) -> None:
    """Append the synthesized W.map entry to the AutoGrid .maps.fld header."""
    if not fld_path.exists():
        return
    text = fld_path.read_text(encoding="utf-8")
    if f"{prefix}.W.map" in text:
        return
    lines = text.splitlines()
    out: list[str] = []
    inserted_label = False
    for line in lines:
        if line.startswith("nspace="):
            out.append(line)
            continue
        if line.startswith("veclen="):
            try:
                cur = int(line.split("=", 1)[1].split()[0])
                out.append(f"veclen={cur + 1}\t\t\t\t# number of affinity values at each point")
                continue
            except ValueError:
                pass
        if line.startswith("label=Electrostatics") and not inserted_label:
            out.append("label=W-affinity\t# component label for variable W")
            inserted_label = True
        out.append(line)
    # Append W variable pointer right before the electrostatic map pointer
    final_lines: list[str] = []
    inserted_var = False
    var_idx = 0
    for line in out:
        if line.startswith("variable "):
            var_idx += 1
            if f"{prefix}.e.map" in line and not inserted_var:
                final_lines.append(
                    f"variable {var_idx} file={prefix}.W.map filetype=ascii skip=6"
                )
                var_idx += 1
                inserted_var = True
            # Renumber subsequent variable lines so indices remain 1..veclen
            rest = line.split(" ", 2)[2]
            final_lines.append(f"variable {var_idx} {rest}")
        else:
            final_lines.append(line)
    fld_path.write_text("\n".join(final_lines) + "\n", encoding="utf-8")


def generate_ad4_maps(
    receptor_pdbqt: str,
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    ligand_pdbqts: Iterable[str],
    workdir: Path,
    *,
    flex_pdbqt: Optional[str] = None,
    hydrate: bool = False,
    spacing: float = DEFAULT_GRID_SPACING,
    timeout: int = 180,
) -> Tuple[Path, list[str]]:
    """Run ``autogrid4`` for a receptor and return ``(map_prefix_path, ligand_types)``.

    Generates all required ``<prefix>.<type>.map``, ``<prefix>.e.map``,
    ``<prefix>.d.map`` and ``<prefix>.maps.fld`` inside ``workdir``. When
    ``hydrate=True``, ensures ``OA`` and ``HD`` maps are computed and synthesizes
    ``<prefix>.W.map`` from them.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    prefix = "receptor"
    sanitized_receptor = _sanitize_pdbqt_for_autogrid(receptor_pdbqt)
    receptor_path = workdir / f"{prefix}.pdbqt"
    receptor_path.write_text(sanitized_receptor, encoding="utf-8")

    receptor_types = extract_pdbqt_atom_types(sanitized_receptor, exclude_water_pseudo=True)
    lig_type_set: set[str] = set()
    for pdbqt in ligand_pdbqts:
        lig_type_set.update(extract_pdbqt_atom_types(pdbqt, exclude_water_pseudo=True))
    if flex_pdbqt:
        lig_type_set.update(extract_pdbqt_atom_types(flex_pdbqt, exclude_water_pseudo=True))
    if hydrate:
        lig_type_set.update(("OA", "HD"))
    ligand_types = sorted(lig_type_set)
    if not ligand_types:
        raise AutoGridError("No AutoDock atom types found in ligand PDBQT(s)")

    npts = compute_grid_npts(size, spacing=spacing)
    param_file = AD4_PARAMETERS_FILE if Path(AD4_PARAMETERS_FILE).exists() else None
    gpf_text = build_gpf_string(
        receptor_filename=receptor_path.name,
        center=center,
        npts=npts,
        ligand_types=ligand_types,
        receptor_types=receptor_types,
        spacing=spacing,
        parameter_file=param_file,
    )
    gpf_path = workdir / f"{prefix}.gpf"
    glg_path = workdir / f"{prefix}.glg"
    gpf_path.write_text(gpf_text, encoding="utf-8")

    try:
        proc = subprocess.run(
            [AUTOGRID_BINARY, "-p", gpf_path.name, "-l", glg_path.name],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise AutoGridError(
            f"AutoGrid4 binary not found at {AUTOGRID_BINARY!r}. "
            "Rebuild the Vina service image to enable AD4 and hydrated docking."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AutoGridError(f"AutoGrid4 timed out after {timeout}s") from exc

    if proc.returncode != 0:
        glg_tail = ""
        if glg_path.exists():
            glg_tail = "\n".join(glg_path.read_text(errors="replace").splitlines()[-20:])
        detail = (proc.stderr or proc.stdout or glg_tail or "unknown error").strip()
        raise AutoGridError(f"AutoGrid4 exited {proc.returncode}: {detail[:600]}")

    expected = [workdir / f"{prefix}.{t}.map" for t in ligand_types] + [
        workdir / f"{prefix}.e.map",
        workdir / f"{prefix}.d.map",
    ]
    missing = [p.name for p in expected if not p.exists()]
    if missing:
        raise AutoGridError(f"AutoGrid4 did not produce expected map(s): {', '.join(missing)}")

    if hydrate:
        synthesize_water_map(
            workdir / f"{prefix}.OA.map",
            workdir / f"{prefix}.HD.map",
            workdir / f"{prefix}.W.map",
        )
        _register_water_in_fld(workdir / f"{prefix}.maps.fld", prefix)
        ligand_types = sorted(set(ligand_types) | {"W"})

    logger.info(
        "Generated AD4 grids in %s: npts=%s, types=%s, hydrate=%s",
        workdir, npts, ligand_types, hydrate,
    )
    return workdir / prefix, ligand_types
