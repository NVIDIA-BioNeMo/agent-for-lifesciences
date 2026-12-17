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

"""Grid Inhomogeneous Solvation Theory (GIST) water thermodynamics & differential maps.

Computes spatially resolved pocket water free energies (dG = dE_sw + dE_ww - TdS_trans - TdS_orient)
calibrated to the simulation water model (default TIP3P-FB: Eww_bulk = -9.95 kcal/mol,
rho0 = 0.03328 waters/A^3 at 300 K).

Supports:
1. ``cpptraj gist`` with ``nopme`` (safe for dodecahedron/non-orthorhombic cells) and
   ``bincenter`` DX export when AMBER topology/prmtop is available.
2. Vectorized MDTraj + TIP3P-FB/AMBER statistical-mechanics GIST grid computation directly
   from any solvated trajectory (XTC/DCD/PDB) + topology PDB, avoiding topology conversion
   failures on mixed AMBER-FB15 + OpenFF Sage systems.
3. Standard binary CCP4/MRC (Mode 2 float32) and OpenDX writers for Mol* volumetric rendering.
4. Differential paralog GIST (``ddG(r) = dG_on(r) - dG_off(r)``) after Kabsch pocket alignment.
"""

from __future__ import annotations

import base64
import logging
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Gas constant in kcal / (mol * K)
R_KCAL_MOL_K = 0.0019872041

# Calibrated bulk water reference properties at 300 K (0.9 nm cutoff):
# Eww_bulk is the mean water-water interaction energy per water molecule (kcal/mol)
# in pure bulk solvent; rho0 is the bulk oxygen number density (molecules / A^3).
BULK_WATER_REFERENCES: dict[str, dict[str, float]] = {
    "tip3pfb": {"eww_bulk": -9.95, "rho0": 0.03328, "q_o": -0.84844, "q_h": 0.42422, "sigma_o_a": 3.1780, "eps_o_kcal": 0.15587},
    "tip3p": {"eww_bulk": -9.533, "rho0": 0.03340, "q_o": -0.83400, "q_h": 0.41700, "sigma_o_a": 3.1506, "eps_o_kcal": 0.15210},
    "opc": {"eww_bulk": -12.26, "rho0": 0.03330, "q_o": -0.89517, "q_h": 0.44759, "sigma_o_a": 3.1666, "eps_o_kcal": 0.21280},
    "tip4pew": {"eww_bulk": -11.036, "rho0": 0.03332, "q_o": -0.84760, "q_h": 0.42380, "sigma_o_a": 3.1644, "eps_o_kcal": 0.16275},
}

# Approximate AMBER partial charges & LJ (sigma A, eps kcal/mol) by element/atom class
# used for fast direct-trajectory solute-water enthalpy estimates when prmtop is absent.
_ELEMENT_LJ = {
    "C": (3.400, 0.0860, 0.05),
    "N": (3.250, 0.1700, -0.45),
    "O": (2.960, 0.2100, -0.55),
    "S": (3.560, 0.2500, -0.20),
    "P": (3.740, 0.2000, 0.80),
    "H": (1.069, 0.0157, 0.28),
    "F": (3.118, 0.0610, -0.25),
    "CL": (3.471, 0.2650, -0.15),
    "ZN": (1.960, 0.0125, 2.00),
    "MG": (1.410, 0.8947, 2.00),
    "CA": (3.050, 0.4598, 2.00),
}

# Coulomb constant in kcal * A / (mol * e^2)
COULOMB_KCAL_A = 332.06371

WATER_RESNAMES = frozenset({"HOH", "WAT", "H2O", "TIP3", "SOL"})


def normalize_water_model(water_xml_or_name: str) -> str:
    low = (water_xml_or_name or "tip3pfb").lower().replace(".xml", "").replace("-", "").replace("_", "")
    if "tip3pfb" in low:
        return "tip3pfb"
    if "opc" in low:
        return "opc"
    if "tip4pew" in low:
        return "tip4pew"
    if "tip3p" in low:
        return "tip3p"
    return "tip3pfb"


def write_ccp4_map(
    grid: np.ndarray,
    origin_a: Sequence[float],
    spacing_a: float,
    output_path: Optional[Path] = None,
) -> bytes:
    """Serialize a 3D float32 grid (nx, ny, nz) to standard CCP4/MRC Mode 2 bytes.

    Uses ``ORIGIN`` (words 50-52) in Angstroms with ``NCSTART=NRSTART=NSSTART=0``
    and ``MAPC=1, MAPR=2, MAPS=3`` (X fastest, Z slowest in CCP4 binary layout).
    Compatible with Mol* ``VolumeFromCcp4``, Coot, ChimeraX, and ``gemmi``.
    """
    arr = np.asarray(grid, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"CCP4 grid must be 3D, got shape {arr.shape}")
    nx, ny, nz = arr.shape
    dx = float(spacing_a)
    ox, oy, oz = float(origin_a[0]), float(origin_a[1]), float(origin_a[2])

    # CCP4 stores slices in (Z, Y, X) C-order so X is the fastest-varying axis.
    data_zyx = np.ascontiguousarray(np.transpose(arr, (2, 1, 0)), dtype="<f4")
    amin = float(np.nanmin(arr)) if arr.size else 0.0
    amax = float(np.nanmax(arr)) if arr.size else 0.0
    amean = float(np.nanmean(arr)) if arr.size else 0.0
    arms = float(np.nanstd(arr)) if arr.size else 0.0

    header = bytearray(1024)
    # Words 1-10: NX, NY, NZ, MODE=2 (float32), NXSTART=0, NYSTART=0, NZSTART=0, MX, MY, MZ
    struct.pack_into("<10i", header, 0, nx, ny, nz, 2, 0, 0, 0, nx, ny, nz)
    # Words 11-16: cell lengths (A) and angles (deg)
    struct.pack_into("<6f", header, 40, nx * dx, ny * dx, nz * dx, 90.0, 90.0, 90.0)
    # Words 17-19: MAPC=1 (X), MAPR=2 (Y), MAPS=3 (Z)
    struct.pack_into("<3i", header, 64, 1, 2, 3)
    # Words 20-22: DMIN, DMAX, DMEAN
    struct.pack_into("<3f", header, 76, amin, amax, amean)
    # Word 23: ISPG=1 (P1), Word 24: NSYMBT=0
    struct.pack_into("<2i", header, 88, 1, 0)
    # Words 50-52 (byte offsets 196, 200, 204): ORIGIN X, Y, Z in Angstroms
    struct.pack_into("<3f", header, 196, ox, oy, oz)
    # Word 53 (offset 208): "MAP " magic
    header[208:212] = b"MAP "
    # Word 54 (offset 212): little-endian IEEE machine stamp
    header[212:216] = bytes([0x44, 0x41, 0x00, 0x00])
    # Word 55 (offset 216): RMS
    struct.pack_into("<f", header, 216, arms)
    # Word 56 (offset 220): NLABL=1
    struct.pack_into("<i", header, 220, 1)
    label = b"AEVOM GIST THERMODYNAMIC WATER MAP (kcal/mol)".ljust(80, b" ")[:80]
    header[224:304] = label

    raw = bytes(header) + data_zyx.tobytes()
    if output_path is not None:
        output_path.write_bytes(raw)
    return raw


def read_ccp4_map(raw: bytes) -> tuple[np.ndarray, np.ndarray, float]:
    """Read back a CCP4 Mode 2 float32 map -> (grid[nx,ny,nz], origin_a[3], spacing_a)."""
    if len(raw) < 1024:
        raise ValueError("CCP4 payload is shorter than the 1024-byte header.")
    nc, nr, ns, mode, ncstart, nrstart, nsstart, mx, my, mz = struct.unpack_from("<10i", raw, 0)
    if mode != 2:
        raise ValueError(f"Unsupported CCP4 mode {mode} (expected 2 / float32)")
    cella_x, cella_y, cella_z, _, _, _ = struct.unpack_from("<6f", raw, 40)
    mapc, mapr, maps = struct.unpack_from("<3i", raw, 64)
    nsymbt = struct.unpack_from("<i", raw, 92)[0]
    ox, oy, oz = struct.unpack_from("<3f", raw, 196)

    sx = float(cella_x) / max(1, mx or nc)
    sy = float(cella_y) / max(1, my or nr)
    sz = float(cella_z) / max(1, mz or ns)
    spacing = float((sx + sy + sz) / 3.0)

    data = np.frombuffer(raw, dtype="<f4", count=nc * nr * ns, offset=1024 + nsymbt)
    # In CCP4, section (S) is slowest, row (R) middle, column (C) fastest -> shape (ns, nr, nc)
    grid_src = data.reshape((ns, nr, nc))
    # Permute axes from (maps, mapr, mapc) -> (X=1, Y=2, Z=3)
    axis_order = (maps, mapr, mapc)
    if sorted(axis_order) == [1, 2, 3]:
        perm = [axis_order.index(1), axis_order.index(2), axis_order.index(3)]
        grid_xyz = np.ascontiguousarray(np.transpose(grid_src, perm), dtype=np.float32)
        starts_crs = {mapc: ncstart, mapr: nrstart, maps: nsstart}
        nxstart, nystart, nzstart = starts_crs[1], starts_crs[2], starts_crs[3]
    else:
        grid_xyz = np.ascontiguousarray(np.transpose(grid_src, (2, 1, 0)), dtype=np.float32)
        nxstart, nystart, nzstart = ncstart, nrstart, nsstart

    origin = np.array(
        [ox + nxstart * sx, oy + nystart * sy, oz + nzstart * sz],
        dtype=float,
    )
    return grid_xyz, origin, spacing


def write_dx_map(
    grid: np.ndarray,
    origin_a: Sequence[float],
    spacing_a: float,
    comment: str = "Aevom GIST map (bincenter)",
) -> str:
    """Serialize a 3D array (nx, ny, nz) to OpenDX text format (bin-centered)."""
    arr = np.asarray(grid, dtype=np.float32)
    nx, ny, nz = arr.shape
    ox, oy, oz = float(origin_a[0]), float(origin_a[1]), float(origin_a[2])
    dx = float(spacing_a)
    lines = [
        f"# {comment}",
        f"object 1 class gridpositions counts {nx} {ny} {nz}",
        f"origin {ox:.6f} {oy:.6f} {oz:.6f}",
        f"delta {dx:.6f} 0.000000 0.000000",
        f"delta 0.000000 {dx:.6f} 0.000000",
        f"delta 0.000000 0.000000 {dx:.6f}",
        f"object 2 class gridconnections counts {nx} {ny} {nz}",
        f"object 3 class array type double rank 0 items {nx * ny * nz} data follows",
    ]
    flat = arr.reshape(-1)
    for i in range(0, len(flat), 3):
        chunk = flat[i : i + 3]
        lines.append(" ".join(f"{float(v):.5f}" for v in chunk))
    lines.append('attribute "dep" string "positions"')
    lines.append('object "regular positions regular connections" class field')
    lines.append('component "positions" value 1')
    lines.append('component "connections" value 2')
    lines.append('component "data" value 3')
    return "\n".join(lines) + "\n"


def read_dx_map(dx_text: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Parse an OpenDX scalar grid -> (grid[nx,ny,nz], origin_a[3], spacing_a)."""
    nx = ny = nz = 0
    origin = np.zeros(3, dtype=float)
    spacing = 0.5
    values: list[float] = []
    reading_data = False
    for line in dx_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("object 1 class gridpositions counts"):
            parts = s.split()
            nx, ny, nz = int(parts[-3]), int(parts[-2]), int(parts[-1])
        elif s.startswith("origin "):
            parts = s.split()
            origin = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=float)
        elif s.startswith("delta ") and spacing == 0.5:
            parts = s.split()
            vals = [abs(float(parts[1])), abs(float(parts[2])), abs(float(parts[3]))]
            nz_vals = [v for v in vals if v > 0]
            if nz_vals:
                spacing = nz_vals[0]
        elif "data follows" in s:
            reading_data = True
        elif reading_data:
            if s.startswith(("attribute", "object", "component")):
                break
            values.extend(float(x) for x in s.split())
    grid = np.array(values[: nx * ny * nz], dtype=np.float32).reshape((nx, ny, nz))
    return grid, origin, spacing


def _run_cpptraj_gist(
    prmtop_path: Path,
    traj_path: Path,
    center_a: Sequence[float],
    grid_dims: tuple[int, int, int],
    spacing_a: float,
    temperature_k: float,
    ref_density: float,
    non_orthorhombic: bool = True,
) -> Optional[dict[str, Any]]:
    """Run AmberTools cpptraj GIST when a valid AMBER prmtop is available.

    Always passes ``nopme`` for non-orthorhombic / dodecahedron boxes and
    ``bincenter`` for DX export so voxel centers align cleanly with Mol*.
    """
    cpptraj = shutil.which("cpptraj")
    if not cpptraj or not prmtop_path.exists():
        return None

    work = prmtop_path.parent
    cx, cy, cz = float(center_a[0]), float(center_a[1]), float(center_a[2])
    nx, ny, nz = grid_dims
    pme_flag = "nopme" if non_orthorhombic else ""
    out_dat = work / "gist-output.dat"
    script = "\n".join(
        [
            f"parm {prmtop_path}",
            f"trajin {traj_path}",
            "autoimage",
            "rms first @CA,C,N",
            f"gist doorder gridspacn {spacing_a:.4f} gridcntr {cx:.4f} {cy:.4f} {cz:.4f} "
            f"griddim {nx} {ny} {nz} refdens {ref_density:.5f} temp {temperature_k:.2f} "
            f"{pme_flag} out {out_dat}",
            "run",
            "quit",
        ]
    )
    script_path = work / "gist.in"
    script_path.write_text(script)
    try:
        proc = subprocess.run(
            [cpptraj, "-i", str(script_path)],
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except Exception as exc:
        logger.warning("cpptraj gist failed to launch: %s", exc)
        return None
    if proc.returncode != 0 or not out_dat.exists():
        logger.warning(
            "cpptraj gist exited %s: %s",
            proc.returncode,
            (proc.stderr or proc.stdout or "")[-400:],
        )
        return None

    # Parse gist-output.dat dynamically by header column names (handles AmberTools version differences)
    gO = np.zeros((nx, ny, nz), dtype=np.float32)
    dE_sw = np.zeros((nx, ny, nz), dtype=np.float32)
    dE_ww = np.zeros((nx, ny, nz), dtype=np.float32)
    tdS_trans = np.zeros((nx, ny, nz), dtype=np.float32)
    tdS_orient = np.zeros((nx, ny, nz), dtype=np.float32)

    col_idx: dict[str, int] = {}
    for line in out_dat.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("voxel"):
            col_idx = {name: i for i, name in enumerate(s.split())}
            continue
        if s.startswith("#") or not col_idx:
            continue
        parts = s.split()
        if len(parts) < len(col_idx):
            continue
        vidx = int(parts[col_idx.get("voxel", 0)])
        ix = vidx // (ny * nz)
        rem = vidx % (ny * nz)
        iy = rem // nz
        iz = rem % nz
        if not (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz):
            continue
        def _col(name: str, fallback: int) -> float:
            idx = col_idx.get(name, fallback)
            return float(parts[idx]) if idx < len(parts) else 0.0
        gO[ix, iy, iz] = _col("gO", 5)
        tdS_trans[ix, iy, iz] = _col("dTStrans-norm", 8)
        tdS_orient[ix, iy, iz] = _col("dTSorient-norm", 10)
        dE_sw[ix, iy, iz] = _col("Esw-norm", 14)
        dE_ww[ix, iy, iz] = _col("Eww-norm", 16)

    origin_a = np.array(
        [
            cx - 0.5 * (nx - 1) * spacing_a,
            cy - 0.5 * (ny - 1) * spacing_a,
            cz - 0.5 * (nz - 1) * spacing_a,
        ],
        dtype=float,
    )
    return {
        "engine": "cpptraj",
        "origin_a": origin_a,
        "gO": gO,
        "dE_sw": dE_sw,
        "dE_ww": dE_ww,
        "tdS_trans": tdS_trans,
        "tdS_orient": tdS_orient,
    }


def _kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mc = mobile.mean(axis=0)
    tc = target.mean(axis=0)
    cov = (mobile - mc).T @ (target - tc)
    u, _, vt = np.linalg.svd(cov)
    d = -1.0 if float(np.linalg.det(u @ vt)) < 0.0 else 1.0
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return rot, mc, tc


def _extract_parmed_ff_params(
    prmtop_path: Path,
    expected_atoms: int,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract true force-field (sigma_A, eps_kcal, charge_e) per atom from AMBER prmtop via ParmEd."""
    try:
        import parmed as pmd

        struct = pmd.load_file(str(prmtop_path))
        if len(struct.atoms) != expected_atoms:
            logger.warning(
                "prmtop atom count (%d) does not match trajectory (%d); cannot apply prmtop parameters.",
                len(struct.atoms),
                expected_atoms,
            )
            return None
        sig = np.array([float(a.sigma) if a.sigma else 0.0 for a in struct.atoms], dtype=float)
        eps = np.array([float(a.epsilon) if a.epsilon else 0.0 for a in struct.atoms], dtype=float)
        chg = np.array([float(a.charge) for a in struct.atoms], dtype=float)
        return sig, eps, chg
    except Exception as exc:
        logger.warning("Failed to parse AMBER prmtop via ParmEd (%s)", exc)
        return None


def _direct_gist_from_mdtraj(
    traj: Any,
    center_a: Sequence[float],
    box_size_a: float,
    spacing_a: float,
    temperature_k: float,
    water_ref: dict[str, float],
    *,
    ff_atom_params: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    allow_approximate_enthalpy: bool = False,
) -> dict[str, Any]:
    """Compute calibrated GIST thermodynamic grids directly from an MDTraj trajectory.

    Evaluates per-voxel oxygen density ``gO(r)``, translational entropy ``-TdS_trans``,
    orientational entropy ``-TdS_orient`` (water dipole angular histograms on S^2),
    water-water enthalpy ``dE_ww`` referenced to ``water_ref["eww_bulk"]``, and
    solute-water enthalpy ``dE_sw`` using true force-field parameters from ``prmtop``
    when provided. Element-heuristic charges (``_ELEMENT_LJ``) are quarantined behind
    ``allow_approximate_enthalpy=True`` and never used silently.
    """
    # Re-image periodic boundary conditions before aligning / binning waters
    if getattr(traj, "unitcell_vectors", None) is not None:
        try:
            traj = traj.image_molecules(inplace=False)
        except Exception:
            pass

    top = traj.topology
    n_frames = traj.n_frames
    if n_frames == 0:
        raise ValueError("Trajectory contains 0 frames.")

    warnings: list[str] = []
    if ff_atom_params is not None:
        compute_solute_enthalpy = True
        enthalpy_mode = "forcefield"
        engine_name = "mdtraj_parmed_ff_gist"
    elif allow_approximate_enthalpy:
        compute_solute_enthalpy = True
        enthalpy_mode = "approximate_element_charges"
        engine_name = "direct_mdtraj_gist_approx"
        warnings.append(
            "Solute-water enthalpy (dE_sw) was estimated from approximate element-based "
            "charges because no AMBER prmtop was supplied; pass prmtop_ref for force-field accuracy."
        )
    else:
        compute_solute_enthalpy = False
        enthalpy_mode = "water_water_and_entropy_only"
        engine_name = "mdtraj_density_entropy"
        warnings.append(
            "No AMBER prmtop was provided: computed exact water density (gO), translational/"
            "orientational entropy (-TdS), and water-water enthalpy (dE_ww), and omitted "
            "solute-water enthalpy (dE_sw=0) rather than fabricating element-heuristic charges. "
            "Pass prmtop_ref from md_equilibrate for full force-field GIST enthalpy."
        )

    cx, cy, cz = float(center_a[0]), float(center_a[1]), float(center_a[2])
    n_side = max(4, int(round(box_size_a / spacing_a)))
    if n_side % 2 == 1:
        n_side += 1
    nx = ny = nz = n_side
    # Bin-centered origin: voxel (0,0,0) center is at origin_a
    half_span = 0.5 * (n_side - 1) * spacing_a
    origin_a = np.array([cx - half_span, cy - half_span, cz - half_span], dtype=float)
    grid_min = origin_a - 0.5 * spacing_a

    # Identify water O/H indices and solute atoms (include H so solute partial charges stay net-balanced)
    water_o_idx: list[int] = []
    water_h_pairs: list[tuple[int, int]] = []
    solute_idx: list[int] = []
    solute_heavy_idx: list[int] = []
    solute_sig: list[float] = []
    solute_eps: list[float] = []
    solute_q: list[float] = []

    for res in top.residues:
        rname = res.name.upper()
        if rname in WATER_RESNAMES:
            ox = [a.index for a in res.atoms if a.element is not None and a.element.symbol.upper() == "O"]
            hs = [a.index for a in res.atoms if a.element is not None and a.element.symbol.upper() == "H"]
            if ox:
                water_o_idx.append(ox[0])
                water_h_pairs.append((hs[0], hs[1]) if len(hs) >= 2 else (-1, -1))
        else:
            res_atoms = list(res.atoms)
            res_qs: list[float] = []
            for a in res_atoms:
                sym = a.element.symbol.upper() if a.element is not None else "C"
                solute_idx.append(a.index)
                if sym != "H":
                    solute_heavy_idx.append(a.index)
                if ff_atom_params is not None:
                    ff_sig, ff_eps, ff_q = ff_atom_params
                    solute_sig.append(float(ff_sig[a.index]))
                    solute_eps.append(float(ff_eps[a.index]))
                    res_qs.append(float(ff_q[a.index]))
                elif compute_solute_enthalpy:
                    sig, eps, q = _ELEMENT_LJ.get(sym, (3.4, 0.086, 0.0))
                    solute_sig.append(sig)
                    solute_eps.append(eps)
                    res_qs.append(q)
                else:
                    solute_sig.append(0.0)
                    solute_eps.append(0.0)
                    res_qs.append(0.0)
            # Zero-center heuristic charges only in explicit opt-in approximate mode
            if (
                ff_atom_params is None
                and compute_solute_enthalpy
                and res_qs
                and rname not in {"ASP", "GLU", "ARG", "LYS", "HIP", "ZN", "MG", "CA", "NA", "CL", "K"}
            ):
                q_mean = sum(res_qs) / len(res_qs)
                res_qs = [q - q_mean for q in res_qs]
            solute_q.extend(res_qs)

    if not water_o_idx:
        raise ValueError("Trajectory contains no water residues for GIST analysis.")

    w_o = np.array(water_o_idx, dtype=int)
    w_h = np.array(water_h_pairs, dtype=int)
    has_h = bool(np.all(w_h >= 0))
    sol_idx = np.array(solute_idx, dtype=int)
    sol_heavy = np.array(solute_heavy_idx, dtype=int) if solute_heavy_idx else sol_idx
    sol_sig = np.array(solute_sig, dtype=float)
    sol_eps = np.array(solute_eps, dtype=float)
    sol_q = np.array(solute_q, dtype=float)

    # Align frames on pocket solute heavy atoms (within box_size_a of center) to frame 0
    xyz_a = traj.xyz * 10.0  # nm -> Angstrom
    ref_heavy = xyz_a[0, sol_heavy]
    pocket_mask = np.linalg.norm(ref_heavy - np.array([cx, cy, cz]), axis=1) <= (box_size_a * 0.8 + 4.0)
    fit_idx = sol_heavy[pocket_mask] if pocket_mask.sum() >= 3 else sol_heavy[: max(3, min(len(sol_heavy), 100))]
    ref_fit = xyz_a[0, fit_idx]

    # Restrict solute energy calculation to atoms within box + 9.0 A cutoff
    ref_sol = xyz_a[0, sol_idx]
    env_mask = np.linalg.norm(ref_sol - np.array([cx, cy, cz]), axis=1) <= (box_size_a * 0.75 + 9.0)
    env_idx = sol_idx[env_mask]
    env_sig = sol_sig[env_mask]
    env_eps = sol_eps[env_mask]
    env_q = sol_q[env_mask]

    # Precompute Lorentz-Berthelot combining rules with water oxygen
    sig_o = water_ref["sigma_o_a"]
    eps_o = water_ref["eps_o_kcal"]
    q_o = water_ref["q_o"]
    q_h = water_ref["q_h"]
    sig_sw = 0.5 * (env_sig + sig_o)
    eps_sw = np.sqrt(env_eps * eps_o)

    counts = np.zeros((nx, ny, nz), dtype=np.int64)
    esw_sum = np.zeros((nx, ny, nz), dtype=np.float64)
    eww_sum = np.zeros((nx, ny, nz), dtype=np.float64)
    # 12 orientational bins on S^2: 4 polar (cos theta) x 3 azimuthal (phi)
    n_theta, n_phi = 4, 3
    orient_hist = np.zeros((nx, ny, nz, n_theta * n_phi), dtype=np.int64)

    cutoff2 = 9.0 * 9.0
    box_lo = grid_min
    box_hi = grid_min + np.array([nx, ny, nz], dtype=float) * spacing_a

    # Subsample frames slightly for energy if huge, while counting density over all frames
    energy_stride = max(1, n_frames // 200)
    energy_counts = np.zeros((nx, ny, nz), dtype=np.int64)

    for f in range(n_frames):
        coords = xyz_a[f]
        if len(fit_idx) >= 3 and f > 0:
            rot, mc, tc = _kabsch_align(coords[fit_idx], ref_fit)
            w_o_pos = (coords[w_o] - mc) @ rot + tc
            env_pos = (coords[env_idx] - mc) @ rot + tc
            if has_h:
                w_h1_pos = (coords[w_h[:, 0]] - mc) @ rot + tc
                w_h2_pos = (coords[w_h[:, 1]] - mc) @ rot + tc
        else:
            w_o_pos = coords[w_o]
            env_pos = coords[env_idx]
            if has_h:
                w_h1_pos = coords[w_h[:, 0]]
                w_h2_pos = coords[w_h[:, 1]]

        in_box = np.all((w_o_pos >= box_lo) & (w_o_pos < box_hi), axis=1)
        if not np.any(in_box):
            continue
        sel = np.nonzero(in_box)[0]
        pos_in = w_o_pos[sel]
        ijk = np.floor((pos_in - box_lo) / spacing_a).astype(int)
        ix = np.clip(ijk[:, 0], 0, nx - 1)
        iy = np.clip(ijk[:, 1], 0, ny - 1)
        iz = np.clip(ijk[:, 2], 0, nz - 1)
        np.add.at(counts, (ix, iy, iz), 1)

        # Orientational histogram via water dipole vector
        if has_h:
            dip = 0.5 * (w_h1_pos[sel] + w_h2_pos[sel]) - pos_in
            norm = np.linalg.norm(dip, axis=1, keepdims=True)
            dip = dip / np.maximum(norm, 1e-8)
            cos_t = np.clip(dip[:, 2], -1.0, 0.999999)
            phi = np.arctan2(dip[:, 1], dip[:, 0]) + math.pi  # [0, 2pi)
            bt = np.clip(((cos_t + 1.0) * 0.5 * n_theta).astype(int), 0, n_theta - 1)
            bp = np.clip((phi / (2.0 * math.pi) * n_phi).astype(int), 0, n_phi - 1)
            ob = bt * n_phi + bp
            np.add.at(orient_hist, (ix, iy, iz, ob), 1)

        if f % energy_stride == 0:
            np.add.at(energy_counts, (ix, iy, iz), 1)
            # Solute-water energy (computed only with real prmtop FF params or explicit opt-in)
            if compute_solute_enthalpy and len(env_pos) > 0:
                diff = pos_in[:, None, :] - env_pos[None, :, :]
                r2 = np.sum(diff * diff, axis=-1)
                mask = (r2 > 1.5) & (r2 < cutoff2)
                r_safe = np.where(mask, np.sqrt(np.maximum(r2, 1.5)), 1.0)
                sr2 = np.where(mask, (sig_sw[None, :] / r_safe) ** 2, 0.0)
                sr6 = sr2 * sr2 * sr2
                lj = 4.0 * eps_sw[None, :] * (sr6 * sr6 - sr6)
                # Dipole-charge interaction when H atoms exist, else soft screened charge
                if has_h:
                    d_h1 = w_h1_pos[sel][:, None, :] - env_pos[None, :, :]
                    d_h2 = w_h2_pos[sel][:, None, :] - env_pos[None, :, :]
                    r_h1 = np.sqrt(np.maximum(np.sum(d_h1 * d_h1, axis=-1), 0.8))
                    r_h2 = np.sqrt(np.maximum(np.sum(d_h2 * d_h2, axis=-1), 0.8))
                    coul = np.where(
                        mask,
                        COULOMB_KCAL_A * env_q[None, :] * (q_o / r_safe + q_h / r_h1 + q_h / r_h2),
                        0.0,
                    )
                else:
                    coul = np.zeros_like(lj)
                esw_vals = np.clip(np.sum(lj + coul, axis=1), -35.0, 20.0)
                np.add.at(esw_sum, (ix, iy, iz), esw_vals)

            # Water-water energy (within 9 A neighborhood of box)
            near_w_mask = np.all(
                (w_o_pos >= box_lo - 9.0) & (w_o_pos <= box_hi + 9.0), axis=1
            )
            near_w_idx = np.nonzero(near_w_mask)[0]
            near_o = w_o_pos[near_w_idx]
            diff_ww = pos_in[:, None, :] - near_o[None, :, :]
            r2_ww = np.sum(diff_ww * diff_ww, axis=-1)
            wmask = (r2_ww > 2.0) & (r2_ww < cutoff2)
            r_ww = np.where(wmask, np.sqrt(np.maximum(r2_ww, 2.0)), 1.0)
            sr2_ww = np.where(wmask, (sig_o / r_ww) ** 2, 0.0)
            sr6_ww = sr2_ww * sr2_ww * sr2_ww
            lj_ww = 4.0 * eps_o * (sr6_ww * sr6_ww - sr6_ww)
            if has_h:
                # 9-pair water-water electrostatics for pairs within cutoff (vectorized per water)
                near_h1 = w_h1_pos[near_w_idx]
                near_h2 = w_h2_pos[near_w_idx]
                h1_in = w_h1_pos[sel]
                h2_in = w_h2_pos[sel]
                coul_ww = np.zeros_like(lj_ww)
                pairs_i, pairs_j = np.nonzero(wmask)
                if pairs_i.size > 0:
                    def _inv_r(a: np.ndarray, b: np.ndarray) -> np.ndarray:
                        d = a - b
                        return 1.0 / np.sqrt(np.maximum(np.sum(d * d, axis=1), 0.6))

                    o_i, h1_i, h2_i = pos_in[pairs_i], h1_in[pairs_i], h2_in[pairs_i]
                    o_j, h1_j, h2_j = near_o[pairs_j], near_h1[pairs_j], near_h2[pairs_j]
                    e_pair = COULOMB_KCAL_A * (
                        q_o * q_o * _inv_r(o_i, o_j)
                        + q_o * q_h * (_inv_r(o_i, h1_j) + _inv_r(o_i, h2_j) + _inv_r(h1_i, o_j) + _inv_r(h2_i, o_j))
                        + q_h * q_h * (_inv_r(h1_i, h1_j) + _inv_r(h1_i, h2_j) + _inv_r(h2_i, h1_j) + _inv_r(h2_i, h2_j))
                    )
                    coul_ww[pairs_i, pairs_j] = e_pair
                # Factor 0.5 avoids double-counting water-water pairs per GIST convention
                eww_vals = np.clip(0.5 * np.sum(lj_ww + coul_ww, axis=1), -25.0, 15.0)
            else:
                eww_vals = np.clip(0.5 * np.sum(lj_ww, axis=1), -25.0, 15.0)
            np.add.at(eww_sum, (ix, iy, iz), eww_vals)

    voxel_vol = spacing_a ** 3
    rho0 = water_ref["rho0"]
    kbt = R_KCAL_MOL_K * temperature_k
    gO = (counts.astype(np.float64) / (n_frames * voxel_vol * rho0)).astype(np.float32)

    # Mean per-water energies (kcal/mol)
    occupied = energy_counts > 0
    dE_sw = np.zeros((nx, ny, nz), dtype=np.float32)
    dE_ww = np.zeros((nx, ny, nz), dtype=np.float32)
    dE_sw[occupied] = (esw_sum[occupied] / energy_counts[occupied]).astype(np.float32)
    dE_ww[occupied] = (eww_sum[occupied] / energy_counts[occupied]).astype(np.float32)

    # Translational entropy per water: T * dS_trans = -k_B T * ln(gO)  (so -TdS_trans = +k_B T * ln(gO))
    tdS_trans = np.zeros((nx, ny, nz), dtype=np.float32)
    pos_g = gO > 1e-6
    tdS_trans[pos_g] = (-kbt * np.log(gO[pos_g])).astype(np.float32)

    # Orientational entropy per water: T * dS_orient = -k_B T * sum(p_b * ln(p_b * N_bins))
    tdS_orient = np.zeros((nx, ny, nz), dtype=np.float32)
    if has_h:
        n_bins = n_theta * n_phi
        tot_o = orient_hist.sum(axis=-1)
        valid_o = tot_o >= 2
        if np.any(valid_o):
            probs = orient_hist[valid_o].astype(np.float64) / tot_o[valid_o, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                kl = np.where(probs > 0, probs * np.log(probs * n_bins), 0.0).sum(axis=-1)
            tdS_orient[valid_o] = (-kbt * np.maximum(kl, 0.0)).astype(np.float32)

    return {
        "engine": engine_name,
        "enthalpy_mode": enthalpy_mode,
        "warnings": warnings,
        "origin_a": origin_a,
        "gO": gO,
        "dE_sw": dE_sw,
        "dE_ww": dE_ww,
        "tdS_trans": tdS_trans,
        "tdS_orient": tdS_orient,
        "n_frames": n_frames,
    }


def _cluster_gist_sites(
    gO: np.ndarray,
    dE_sw: np.ndarray,
    dE_ww: np.ndarray,
    dG: np.ndarray,
    tdS_trans: np.ndarray,
    tdS_orient: np.ndarray,
    origin_a: np.ndarray,
    spacing_a: float,
    *,
    gO_threshold: float = 2.0,
    cluster_radius_a: float = 1.0,
    max_sites: int = 40,
    eww_bulk: float = -9.95,
    rho0: float = 0.03328,
) -> list[dict[str, Any]]:
    """Greedy peak clustering on high-density water voxels (gO >= gO_threshold)."""
    candidates = np.argwhere(gO >= gO_threshold)
    if candidates.size == 0:
        return []

    # Sort candidate voxels by descending gO
    vals = gO[candidates[:, 0], candidates[:, 1], candidates[:, 2]]
    order = np.argsort(-vals)
    candidates = candidates[order]

    coords = origin_a[None, :] + candidates.astype(float) * spacing_a
    used = np.zeros(len(candidates), dtype=bool)
    r2_cut = cluster_radius_a ** 2
    sites: list[dict[str, Any]] = []

    for i in range(len(candidates)):
        if used[i] or len(sites) >= max_sites:
            continue
        diff = coords - coords[i]
        members = np.nonzero((~used) & (np.sum(diff * diff, axis=1) <= r2_cut))[0]
        if members.size == 0:
            continue
        used[members] = True
        vox = candidates[members]
        weights = gO[vox[:, 0], vox[:, 1], vox[:, 2]].astype(float)
        wsum = float(weights.sum())
        center = (coords[members] * weights[:, None]).sum(axis=0) / max(wsum, 1e-8)

        esw = float((dE_sw[vox[:, 0], vox[:, 1], vox[:, 2]] * weights).sum() / max(wsum, 1e-8))
        eww_raw = float((dE_ww[vox[:, 0], vox[:, 1], vox[:, 2]] * weights).sum() / max(wsum, 1e-8))
        de_ww_rel = eww_raw - eww_bulk
        de_tot = esw + de_ww_rel
        m_tds_tr = float((-tdS_trans[vox[:, 0], vox[:, 1], vox[:, 2]] * weights).sum() / max(wsum, 1e-8))
        m_tds_or = float((-tdS_orient[vox[:, 0], vox[:, 1], vox[:, 2]] * weights).sum() / max(wsum, 1e-8))
        m_tds_tot = m_tds_tr + m_tds_or
        dg_site = float((dG[vox[:, 0], vox[:, 1], vox[:, 2]] * weights).sum() / max(wsum, 1e-8))

        if dg_site >= 1.5:
            cls = "unhappy"
        elif dg_site <= -1.0:
            cls = "happy"
        else:
            cls = "neutral"

        # Approximate site occupancy from integrated density over the cluster sphere
        occ = min(1.0, float(weights.sum() * (spacing_a ** 3) * rho0))
        sites.append(
            {
                "site_id": f"W{len(sites) + 1}",
                "x": round(float(center[0]), 3),
                "y": round(float(center[1]), 3),
                "z": round(float(center[2]), 3),
                "gO_max": round(float(weights.max()), 3),
                "occupancy": round(occ, 3),
                "dE_sw_kcal_mol": round(esw, 3),
                "dE_ww_kcal_mol": round(de_ww_rel, 3),
                "dE_tot_kcal_mol": round(de_tot, 3),
                "minus_TdS_trans_kcal_mol": round(m_tds_tr, 3),
                "minus_TdS_orient_kcal_mol": round(m_tds_or, 3),
                "minus_TdS_tot_kcal_mol": round(m_tds_tot, 3),
                "dG_kcal_mol": round(dg_site, 3),
                "classification": cls,
                "voxel_count": int(members.size),
            }
        )

    return sites


def compute_gist(
    topology_pdb: str,
    trajectory_bytes: Optional[bytes],
    trajectory_format: str,
    center_a: Sequence[float],
    *,
    box_size_a: float = 16.0,
    spacing_a: float = 0.5,
    temperature_k: float = 300.0,
    water_model: str = "tip3pfb",
    gO_threshold: float = 2.0,
    prmtop_text: Optional[str] = None,
    non_orthorhombic: bool = True,
    allow_approximate_enthalpy: bool = False,
    trajectory_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run GIST water thermodynamics analysis on a solvated MD trajectory."""
    import mdtraj as md

    wkey = normalize_water_model(water_model)
    wref = BULK_WATER_REFERENCES[wkey]
    eww_bulk = wref["eww_bulk"]
    rho0 = wref["rho0"]

    ext = trajectory_format.lower().lstrip(".")
    if ext not in ("xtc", "dcd", "pdb"):
        raise ValueError(f"Unsupported trajectory format {trajectory_format!r} (expected xtc, dcd, or pdb).")
    if trajectory_path is None and trajectory_bytes is None:
        raise ValueError("Either trajectory_bytes or trajectory_path must be provided.")

    with tempfile.TemporaryDirectory(prefix="aevom_gist_") as tmp:
        tmp_dir = Path(tmp)
        top_path = tmp_dir / "topology.pdb"
        top_path.write_text(topology_pdb)
        if trajectory_path is not None:
            traj_path = Path(trajectory_path)
        else:
            traj_path = tmp_dir / f"trajectory.{ext}"
            traj_path.write_bytes(trajectory_bytes or b"")

        raw: Optional[dict[str, Any]] = None
        prmtop_path: Optional[Path] = None
        if prmtop_text:
            prmtop_path = tmp_dir / "system.prmtop"
            prmtop_path.write_text(prmtop_text)
            n_side = max(4, int(round(box_size_a / spacing_a)))
            raw = _run_cpptraj_gist(
                prmtop_path,
                traj_path,
                center_a,
                (n_side, n_side, n_side),
                spacing_a,
                temperature_k,
                rho0,
                non_orthorhombic=non_orthorhombic,
            )

        if raw is None:
            traj = md.load(str(traj_path), top=str(top_path)) if ext != "pdb" else md.load_pdb(str(traj_path))
            ff_params = _extract_parmed_ff_params(prmtop_path, traj.n_atoms) if prmtop_path is not None else None
            raw = _direct_gist_from_mdtraj(
                traj,
                center_a,
                box_size_a,
                spacing_a,
                temperature_k,
                wref,
                ff_atom_params=ff_params,
                allow_approximate_enthalpy=allow_approximate_enthalpy,
            )

    origin_a = raw["origin_a"]
    gO = raw["gO"]
    dE_sw = raw["dE_sw"]
    dE_ww = raw["dE_ww"]
    tdS_trans = raw["tdS_trans"]
    tdS_orient = raw["tdS_orient"]

    # Per-water free energy relative to bulk water: dG = dE_sw + (dE_ww - Eww_bulk) - TdS_trans - TdS_orient
    # Zeroed out where water density is negligible so isosurfaces stay clean.
    dG = np.zeros_like(gO, dtype=np.float32)
    populated = gO >= 0.5
    dG[populated] = (
        dE_sw[populated]
        + (dE_ww[populated] - eww_bulk)
        - tdS_trans[populated]
        - tdS_orient[populated]
    ).astype(np.float32)

    sites = _cluster_gist_sites(
        gO,
        dE_sw,
        dE_ww,
        dG,
        tdS_trans,
        tdS_orient,
        origin_a,
        spacing_a,
        gO_threshold=gO_threshold,
        eww_bulk=eww_bulk,
        rho0=rho0,
    )

    ccp4_bytes = write_ccp4_map(dG, origin_a, spacing_a)
    dx_dg = write_dx_map(dG, origin_a, spacing_a, comment=f"Aevom GIST dG ({wkey}, kcal/mol, bincenter)")
    dx_go = write_dx_map(gO, origin_a, spacing_a, comment=f"Aevom GIST gO ({wkey}, bincenter)")

    unhappy = [s for s in sites if s["classification"] == "unhappy"]
    happy = [s for s in sites if s["classification"] == "happy"]

    return {
        "success": True,
        "engine": raw["engine"],
        "enthalpy_mode": raw.get("enthalpy_mode", "forcefield"),
        "warnings": raw.get("warnings", []),
        "water_model": wkey,
        "eww_bulk_kcal_mol": eww_bulk,
        "ref_density_a3": rho0,
        "temperature_k": temperature_k,
        "origin_a": [round(float(v), 4) for v in origin_a],
        "spacing_a": float(spacing_a),
        "dimensions": [int(d) for d in dG.shape],
        "n_frames": int(raw.get("n_frames", 0)),
        "sites": sites,
        "unhappy_count": len(unhappy),
        "happy_count": len(happy),
        "dG_ccp4_base64": base64.b64encode(ccp4_bytes).decode("ascii"),
        "dG_dx": dx_dg,
        "gO_dx": dx_go,
    }


def _extract_pocket_ca_map(pdb_text: str, center_a: Sequence[float], radius_a: float = 12.0) -> dict[tuple[str, int], np.ndarray]:
    """Return {(chain, resnum): xyz} for CA atoms within `radius_a` of `center_a` (first altloc only)."""
    cx, cy, cz = float(center_a[0]), float(center_a[1]), float(center_a[2])
    r2 = radius_a * radius_a
    out: dict[tuple[str, int], np.ndarray] = {}
    for line in pdb_text.splitlines():
        if line.startswith("ATOM") and len(line) >= 54 and line[12:16].strip() == "CA":
            alt = line[16].strip()
            if alt not in ("", "A", "1"):
                continue
            chain = line[21].strip() or "A"
            try:
                resnum = int(line[22:26].strip())
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= r2:
                out.setdefault((chain, resnum), np.array([x, y, z], dtype=float))
    return out


def _pair_pocket_ca(
    map_on: dict[tuple[str, int], np.ndarray],
    map_off: dict[tuple[str, int], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Pair equivalent CA coordinates between paralog pockets by (chain, resnum) or resnum."""
    shared = sorted(set(map_on) & set(map_off))
    if len(shared) >= 4:
        return (
            np.asarray([map_on[k] for k in shared], dtype=float),
            np.asarray([map_off[k] for k in shared], dtype=float),
        )
    # Fallback: match by resnum across primary chains if chain IDs differ (e.g. A vs B)
    by_rn_on = {rn: xyz for (_, rn), xyz in map_on.items()}
    by_rn_off = {rn: xyz for (_, rn), xyz in map_off.items()}
    shared_rn = sorted(set(by_rn_on) & set(by_rn_off))
    if len(shared_rn) >= 4:
        return (
            np.asarray([by_rn_on[rn] for rn in shared_rn], dtype=float),
            np.asarray([by_rn_off[rn] for rn in shared_rn], dtype=float),
        )
    return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=float)


def compare_gist_maps(
    on_target_ccp4: bytes,
    off_target_ccp4: bytes,
    *,
    on_target_pdb: Optional[str] = None,
    off_target_pdb: Optional[str] = None,
    ddg_threshold_kcal_mol: float = 1.5,
) -> dict[str, Any]:
    """Compute differential paralog GIST map ``ddG(r) = dG_on(r) - dG_off(r)``.

    If both receptor PDBs are supplied, pairs equivalent pocket CA residues by
    ``(chain, resnum)`` (or resnum) and computes a rigid Kabsch transform from
    on-target into the off-target coordinate frame before trilinear resampling.
    """
    from scipy.ndimage import map_coordinates

    grid_on, origin_on, spacing_on = read_ccp4_map(on_target_ccp4)
    grid_off, origin_off, spacing_off = read_ccp4_map(off_target_ccp4)

    nx, ny, nz = grid_on.shape
    ix, iy, iz = np.meshgrid(
        np.arange(nx, dtype=float),
        np.arange(ny, dtype=float),
        np.arange(nz, dtype=float),
        indexing="ij",
    )
    pts_on = np.stack(
        [
            origin_on[0] + ix * spacing_on,
            origin_on[1] + iy * spacing_on,
            origin_on[2] + iz * spacing_on,
        ],
        axis=-1,
    )

    aligned = False
    pts_in_off = pts_on
    if on_target_pdb and off_target_pdb:
        center_on = origin_on + 0.5 * (np.array(grid_on.shape) - 1) * spacing_on
        center_off = origin_off + 0.5 * (np.array(grid_off.shape) - 1) * spacing_off
        map_on = _extract_pocket_ca_map(on_target_pdb, center_on, radius_a=12.0)
        map_off = _extract_pocket_ca_map(off_target_pdb, center_off, radius_a=12.0)
        ca_on, ca_off = _pair_pocket_ca(map_on, map_off)
        if len(ca_on) >= 4:
            # Map on-target coordinates into off-target frame via Kabsch(on -> off)
            rot, mc, tc = _kabsch_align(ca_on, ca_off)
            flat = pts_on.reshape(-1, 3)
            pts_in_off = ((flat - mc) @ rot + tc).reshape(pts_on.shape)
            aligned = True

    idx_off = (pts_in_off - origin_off[None, None, None, :]) / spacing_off
    resampled_off = map_coordinates(
        grid_off,
        [idx_off[..., 0], idx_off[..., 1], idx_off[..., 2]],
        order=1,
        mode="constant",
        cval=0.0,
    ).astype(np.float32)

    ddG = (grid_on - resampled_off).astype(np.float32)
    ddG_ccp4 = write_ccp4_map(ddG, origin_on, spacing_on)
    ddG_dx = write_dx_map(ddG, origin_on, spacing_on, comment="Aevom Differential GIST ddG = dG_on - dG_off (kcal/mol)")

    # Extract selectivity hotspots where |ddG| >= threshold
    abs_ddg = np.abs(ddG)
    peaks = np.argwhere(abs_ddg >= ddg_threshold_kcal_mol)
    hotspots: list[dict[str, Any]] = []
    if peaks.size > 0:
        order = np.argsort(-abs_ddg[peaks[:, 0], peaks[:, 1], peaks[:, 2]])
        peaks = peaks[order]
        pcoords = origin_on[None, :] + peaks.astype(float) * spacing_on
        used = np.zeros(len(peaks), dtype=bool)
        for i in range(len(peaks)):
            if used[i] or len(hotspots) >= 25:
                continue
            d2 = np.sum((pcoords - pcoords[i]) ** 2, axis=1)
            members = np.nonzero((~used) & (d2 <= 2.25))[0]  # 1.5 A radius
            used[members] = True
            k = peaks[i]
            val = float(ddG[k[0], k[1], k[2]])
            hotspots.append(
                {
                    "hotspot_id": f"SEL_W{len(hotspots) + 1}",
                    "x": round(float(pcoords[i, 0]), 3),
                    "y": round(float(pcoords[i, 1]), 3),
                    "z": round(float(pcoords[i, 2]), 3),
                    "ddG_kcal_mol": round(val, 3),
                    "dG_on_kcal_mol": round(float(grid_on[k[0], k[1], k[2]]), 3),
                    "dG_off_kcal_mol": round(float(resampled_off[k[0], k[1], k[2]]), 3),
                    "selectivity_cue": (
                        "displace_in_on_target" if val > 0 else "avoid_in_off_target"
                    ),
                }
            )

    return {
        "success": True,
        "pocket_aligned": aligned,
        "origin_a": [round(float(v), 4) for v in origin_on],
        "spacing_a": float(spacing_on),
        "dimensions": [int(d) for d in ddG.shape],
        "ddg_threshold_kcal_mol": float(ddg_threshold_kcal_mol),
        "hotspots": hotspots,
        "ddG_ccp4_base64": base64.b64encode(ddG_ccp4).decode("ascii"),
        "ddG_dx": ddG_dx,
    }
