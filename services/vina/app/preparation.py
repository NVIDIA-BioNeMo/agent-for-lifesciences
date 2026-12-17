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

"""Molecular preparation for Autodock Vina using established libraries.

This module provides functions to convert PDB (receptor) and SDF (ligand)
formats to PDBQT format required by Autodock Vina.

Uses:
- OpenBabel for receptor PDB → PDBQT conversion (robust, handles charges and atom types)
- Meeko for ligand SDF → PDBQT conversion (proper torsion tree for flexible docking)
"""

import hashlib
import json
import logging
import re
import resource
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

DEFAULT_SEED = 42

logger = logging.getLogger(__name__)

# #region agent log
import os as _os

DEBUG_LOG_PATH = _os.environ.get("DEBUG_LOG_PATH", "/app/debug_logs/debug.log")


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
# PDBQT Format Detection
# =============================================================================

# AutoDock/Vina atom types found in column 77-79 of PDBQT files
_VINA_ATOM_TYPES = frozenset(
    {
        "A",
        "C",
        "N",
        "NA",
        "OA",
        "O",
        "SA",
        "S",
        "HD",
        "H",
        "F",
        "Cl",
        "Br",
        "I",
        "P",
        "Fe",
        "Zn",
        "Mg",
        "Ca",
        "Mn",
    }
)


# Record types that appear only in raw PDB files, never in a prepared PDBQT
# receptor. Their presence is a definitive "this is raw PDB, prepare it"
# signal that overrides the ambiguous column-77 atom-type heuristic below.
_RAW_PDB_ONLY_RECORDS = (
    "HEADER", "TITLE", "COMPND", "SOURCE", "KEYWDS", "EXPDTA", "AUTHOR",
    "REVDAT", "JRNL", "SEQRES", "HELIX", "SHEET", "CRYST1", "ORIGX", "SCALE",
    "MTRIX", "MODEL", "ENDMDL", "DBREF", "SEQADV", "MODRES", "FORMUL", "HETNAM",
)


def is_pdbqt(content: str) -> bool:
    """Detect whether *content* is already in PDBQT format.

    Heuristic: look at the first 50 ATOM/HETATM lines.  If the majority
    have a recognised Vina atom-type token in columns 77-79 **or** the
    file contains the Meeko/AutoDockTools ``REMARK  Name =`` header, we
    classify it as PDBQT.

    The column-77 test alone is ambiguous: a bare element symbol (``C``,
    ``N``, ``O``, ``S``) sits in the same columns of a raw PDB ATOM line and is
    *also* a valid Vina atom type, so a plain RCSB structure -- especially a
    biological assembly, which RSCB wraps in ``MODEL``/``ENDMDL`` and ships with
    ``COMPND`` headers -- was being misread as already-prepared PDBQT. The
    preparation step was then skipped and the raw, multi-model PDB handed
    straight to Vina, which rejected it ("Unexpected multi-MODEL tag" /
    "inappropriate tag ... COMPND"). A prepared PDBQT never contains any of the
    raw-PDB-only records below, so seeing one is a decisive vote for raw PDB.
    """
    has_header = False
    vina_type_hits = 0
    atom_lines_checked = 0
    max_check = 50

    for line in content.split("\n"):
        # A record that only exists in raw PDBs settles it immediately. These
        # records precede the first ATOM line, so they are always seen before
        # the atom-line budget below is exhausted.
        if line.startswith(_RAW_PDB_ONLY_RECORDS):
            return False

        if line.startswith("REMARK") and "active torsions:" in line:
            has_header = True

        if atom_lines_checked >= max_check:
            break

        if line.startswith(("ATOM", "HETATM")) and len(line) >= 78:
            atom_lines_checked += 1
            charge_field = line[66:76].strip()
            has_charge = False
            if charge_field:
                try:
                    float(charge_field)
                    has_charge = True
                except ValueError:
                    has_charge = False
            token = line[77:].split()[0] if line[77:].strip() else ""
            if has_charge and token in _VINA_ATOM_TYPES:
                vina_type_hits += 1

    if has_header:
        return True
    if atom_lines_checked > 0 and vina_type_hits / atom_lines_checked > 0.5:
        return True
    return False


class PDBQTValidationError(Exception):
    """Raised when a pre-prepared PDBQT fails lightweight validation."""

    pass


# Upper bound for pre-prepared PDBQT receptors (generous -- the 10 MB PDB
# limit does not apply because PDBQT includes hydrogens and charge columns).
MAX_PDBQT_SIZE_MB = 150
MAX_PDBQT_ATOMS = 100_000


def validate_pdbqt_receptor(pdbqt_content: str) -> dict:
    """Lightweight validation for an already-prepared PDBQT receptor.

    Checks coordinate sanity and atom count but does **not** re-prepare
    the file or enforce the strict PDB size limit.

    Returns:
        Dict with ``total_atoms``, ``file_size_kb``, ``chains``.

    Raises:
        PDBQTValidationError: on clearly broken files.
    """
    size_kb = len(pdbqt_content) / 1024
    if size_kb > MAX_PDBQT_SIZE_MB * 1024:
        raise PDBQTValidationError(
            f"PDBQT file too large: {size_kb:.1f} KB > {MAX_PDBQT_SIZE_MB} MB limit"
        )

    atom_count = 0
    invalid_coords = 0
    chains: set[str] = set()

    for line in pdbqt_content.split("\n"):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atom_count += 1

        if len(line) > 21:
            chains.add(line[21])

        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            import math

            if any(math.isnan(c) or math.isinf(c) for c in (x, y, z)):
                invalid_coords += 1
        except (ValueError, IndexError):
            invalid_coords += 1

    if atom_count == 0:
        raise PDBQTValidationError("PDBQT file contains no ATOM/HETATM records")
    if atom_count > MAX_PDBQT_ATOMS:
        raise PDBQTValidationError(
            f"PDBQT has {atom_count} atoms (limit {MAX_PDBQT_ATOMS})"
        )
    if invalid_coords > atom_count * 0.1:
        raise PDBQTValidationError(
            f"Too many invalid coordinates: {invalid_coords}/{atom_count}"
        )

    logger.info(
        f"PDBQT validation passed: {atom_count} atoms, "
        f"{len(chains)} chains, {size_kb:.0f} KB"
    )
    return {
        "total_atoms": atom_count,
        "file_size_kb": size_kb,
        "chains": list(chains),
    }


# =============================================================================
# PDB Validation for Pathological Structures
# =============================================================================

# Safety limits to prevent OOM from pathological structures
MAX_INPUT_ATOMS = 15000  # Max atoms in input PDB (before H added)
MAX_OUTPUT_ATOMS = 50000  # Max atoms after hydrogen addition
MAX_PDB_SIZE_MB = 10  # Max PDB file size in MB
COORD_LIMIT = 9999.0  # Max reasonable coordinate value


class PDBValidationError(Exception):
    """Raised when PDB structure fails validation checks."""

    pass


def validate_pdb_structure(pdb_content: str) -> dict:
    """Validate PDB structure and return statistics.

    Checks for pathological conditions that could cause OOM or crashes:
    - Excessive atom count
    - Invalid coordinates (NaN, Inf, extremely large)
    - Missing element symbols
    - Duplicate atoms at same position
    - File size limits

    Args:
        pdb_content: PDB format string.

    Returns:
        Dict with validation results and statistics.

    Raises:
        PDBValidationError: If structure fails critical validation.
    """
    stats = {
        "file_size_kb": len(pdb_content) / 1024,
        "total_lines": pdb_content.count("\n"),
        "atom_count": 0,
        "hetatm_count": 0,
        "missing_elements": 0,
        "invalid_coords": 0,
        "coord_warnings": [],
        "duplicate_positions": 0,
        "residue_count": 0,
        "chains": set(),
    }

    # Check file size
    if stats["file_size_kb"] > MAX_PDB_SIZE_MB * 1024:
        raise PDBValidationError(
            f"PDB file too large: {stats['file_size_kb']:.1f}KB > {MAX_PDB_SIZE_MB}MB limit"
        )

    seen_positions = set()
    residues = set()

    for line in pdb_content.split("\n"):
        record_type = line[:6].strip() if len(line) >= 6 else ""

        if record_type == "ATOM":
            stats["atom_count"] += 1
        elif record_type == "HETATM":
            stats["hetatm_count"] += 1
        else:
            continue

        # Check element symbol (columns 77-78)
        if len(line) < 78 or not line[76:78].strip():
            stats["missing_elements"] += 1

        # Extract coordinates (columns 31-54)
        try:
            x = float(line[30:38].strip()) if len(line) > 38 else 0
            y = float(line[38:46].strip()) if len(line) > 46 else 0
            z = float(line[46:54].strip()) if len(line) > 54 else 0

            # Check for invalid values
            import math

            if any(math.isnan(c) or math.isinf(c) for c in [x, y, z]):
                stats["invalid_coords"] += 1
                stats["coord_warnings"].append(
                    f"NaN/Inf at atom {stats['atom_count'] + stats['hetatm_count']}"
                )
            elif any(abs(c) > COORD_LIMIT for c in [x, y, z]):
                stats["invalid_coords"] += 1
                stats["coord_warnings"].append(
                    f"Extreme coord at atom {stats['atom_count'] + stats['hetatm_count']}: ({x:.1f}, {y:.1f}, {z:.1f})"
                )

            # Check for duplicate positions (rounded to 0.1 Å)
            pos_key = (round(x, 1), round(y, 1), round(z, 1))
            if pos_key in seen_positions:
                stats["duplicate_positions"] += 1
            seen_positions.add(pos_key)

        except (ValueError, IndexError):
            stats["invalid_coords"] += 1

        # Track residues and chains
        if len(line) > 26:
            chain = line[21] if len(line) > 21 else " "
            res_num = line[22:26].strip() if len(line) > 26 else ""
            res_name = line[17:20].strip() if len(line) > 20 else ""
            residues.add((chain, res_num, res_name))
            stats["chains"].add(chain)

    stats["residue_count"] = len(residues)
    stats["chains"] = list(stats["chains"])
    stats["total_atoms"] = stats["atom_count"] + stats["hetatm_count"]

    # Critical validation checks
    if stats["total_atoms"] > MAX_INPUT_ATOMS:
        raise PDBValidationError(
            f"Too many atoms: {stats['total_atoms']} > {MAX_INPUT_ATOMS} limit. "
            "This structure is too large for safe docking."
        )

    if stats["invalid_coords"] > stats["total_atoms"] * 0.1:  # >10% invalid
        raise PDBValidationError(
            f"Too many invalid coordinates: {stats['invalid_coords']} of {stats['total_atoms']} atoms. "
            "This structure appears corrupted."
        )

    # #region agent log
    _debug_log(
        "F",
        "preparation.py:validate_pdb_structure",
        "PDB validation complete",
        {
            "total_atoms": stats["total_atoms"],
            "residue_count": stats["residue_count"],
            "missing_elements": stats["missing_elements"],
            "invalid_coords": stats["invalid_coords"],
            "duplicate_positions": stats["duplicate_positions"],
            "file_size_kb": round(stats["file_size_kb"], 2),
        },
    )
    # #endregion

    return stats


def prepare_receptor(
    pdb_content: str,
    remove_water: bool = True,
    remove_heteroatoms: bool = False,
    ph: float = 7.4,
) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """Convert PDB to PDBQT format for receptor using OpenBabel.

    OpenBabel handles proper PDBQT formatting including:
    - Correct column alignment
    - Gasteiger partial charge assignment
    - AutoDock atom type assignment

    Args:
        pdb_content: PDB format string of the receptor.
        remove_water: Remove water molecules (HOH, WAT).
        remove_heteroatoms: Remove all heteroatoms (ligands, cofactors).
        ph: pH for protonation state (used by OpenBabel).

    Returns:
        Tuple of (pdbqt_string, num_atoms, error_message).
        On success: (pdbqt, atom_count, None)
        On failure: (None, None, error_message)
    """
    try:
        # Validate PDB structure before processing
        try:
            validation = validate_pdb_structure(pdb_content)
            logger.info(
                f"PDB validation passed: {validation['total_atoms']} atoms, "
                f"{validation['residue_count']} residues, "
                f"{validation['missing_elements']} missing elements"
            )

            # Warn about potential issues
            if validation["missing_elements"] > 100:
                logger.warning(
                    f"PDB has {validation['missing_elements']} atoms with missing element symbols. "
                    "This may indicate a non-standard structure (e.g., from OpenFold3)."
                )
            if validation["duplicate_positions"] > 50:
                logger.warning(
                    f"PDB has {validation['duplicate_positions']} atoms at duplicate positions. "
                    "This may indicate structural issues."
                )

        except PDBValidationError as e:
            logger.error(f"PDB validation failed: {e}")
            return None, None, str(e)

        # Try OpenBabel first (preferred method)
        try:
            from openbabel import openbabel

            return _prepare_receptor_openbabel(
                pdb_content, remove_water, remove_heteroatoms, ph
            )
        except ImportError:
            logger.warning(
                "OpenBabel not available, using fallback receptor preparation"
            )
            return _prepare_receptor_fallback(
                pdb_content, remove_water, remove_heteroatoms, ph
            )
    except Exception as e:
        logger.exception("Failed to prepare receptor")
        return None, None, f"Receptor preparation failed: {str(e)}"


def _clamp_overprotonated_implicit_h(mol) -> int:
    """Clamp implicit H counts exceeding period-2 octet valence or hybridization capacity.

    OpenBabel 3.1's ``CorrectForPH()`` has an upstream bug on PDBs that already
    contain explicit hydrogens or formal charges (e.g. ``ARG NH2 N1+`` or
    protonated ``LYS NZ``): ``DeleteHydrogens()`` folds prior explicit H counts
    into ``impH`` and ``phmodel`` then increments ``impH`` again on ``[N] >> [N+]``
    transforms. That leaves ``sp2`` arginine ``NH1``/``NH2`` with ``impH=3``
    (degree 4 / pentavalent ``=NH3+``) and ``LYS NZ`` with ``impH=4`` (``-NH4+``).

    When ``AddHydrogens()`` then tries to place a 4th bond on an ``sp2`` atom
    whose three planar bonds sum to zero, ``OBAtom::GetNewBondVector()`` falls
    back to ``randomUnitVector()``. Those unseeded random hydrogens can land as
    close as 0.34 A to ``ARG CZ``, causing AutoDock Vina's bond perception to
    occlude all three ``CZ-N`` bonds and mistype ``CZ`` as hydrophobic (``C_H``),
    and causing OpenBabel to mistype ``ARG NH1/NH2`` as acceptors (``NA``).
    """
    from openbabel import openbabel

    clamped = 0
    for atom in openbabel.OBMolAtomIter(mol):
        z = atom.GetAtomicNum()
        if z not in (6, 7, 8):
            continue
        imp_h = atom.GetImplicitHCount()
        if imp_h <= 0:
            continue
        bond_orders = [b.GetBondOrder() for b in openbabel.OBAtomBondIter(atom)]
        if any(bo > 3 for bo in bond_orders):
            continue
        bo_sum = sum(bond_orders)
        charge = atom.GetFormalCharge()
        hyb = atom.GetHyb()
        deg = atom.GetExplicitDegree()

        # Period-2 octet valence ceiling: C <= 4, N <= 3 + q (max 4), O <= 2 + q (max 3).
        if z == 6:
            max_bo = 4
        elif z == 7:
            max_bo = min(4, max(0, 3 + charge))
        else:
            max_bo = min(3, max(0, 2 + charge))
        max_h = max(0, max_bo - bo_sum)

        # Hybridization geometry ceiling: sp/sp2/sp3 atoms accept at most hyb + 1 bonds.
        if hyb in (1, 2, 3):
            max_h = min(max_h, max(0, (hyb + 1) - deg))

        if imp_h > max_h:
            atom.SetImplicitHCount(max_h)
            clamped += 1
    return clamped


def _prepare_receptor_openbabel(
    pdb_content: str,
    remove_water: bool = True,
    remove_heteroatoms: bool = False,
    ph: float = 7.4,
) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """Prepare receptor using OpenBabel (preferred method).

    OpenBabel properly handles PDBQT format with correct:
    - Column alignment and spacing
    - Gasteiger charge assignment
    - AutoDock atom typing
    """
    from openbabel import openbabel

    # #region agent log
    pdb_lines = len(pdb_content.split("\n"))
    _debug_log(
        "B",
        "preparation.py:_prepare_receptor_openbabel:entry",
        "Starting receptor preparation",
        {"pdb_lines": pdb_lines},
    )
    # #endregion

    # Pre-process PDB to remove water/heteroatoms if requested
    if remove_water or remove_heteroatoms:
        pdb_content = _filter_pdb_content(pdb_content, remove_water, remove_heteroatoms)

    # Create OpenBabel conversion objects
    obConversion = openbabel.OBConversion()
    obConversion.SetInAndOutFormats("pdb", "pdbqt")

    # Set options for PDBQT output
    # -xr: Output as rigid receptor (no flexible residues)
    # -xc: Combine all residues (don't split by residue)
    obConversion.AddOption("r", obConversion.OUTOPTIONS)  # rigid receptor

    # Create molecule and read PDB
    mol = openbabel.OBMol()

    # Read from string
    success = obConversion.ReadString(mol, pdb_content)
    if not success:
        return None, None, "OpenBabel failed to parse PDB content"

    # #region agent log
    atoms_before_h = mol.NumAtoms()
    _debug_log(
        "B",
        "preparation.py:_prepare_receptor_openbabel:before_add_hydrogens",
        "Before AddHydrogens",
        {"num_atoms_before": atoms_before_h},
    )
    # #endregion

    # Apply pH-dependent protonation, clamp any OpenBabel CorrectForPH()
    # over-protonation (e.g. hypervalent sp2 ARG NH1/NH2 or pentavalent LYS NZ),
    # then materialize explicit hydrogens deterministically.
    mol.CorrectForPH(ph)
    clamped_atoms = _clamp_overprotonated_implicit_h(mol)
    if clamped_atoms:
        logger.debug(
            f"Clamped over-protonated implicit H on {clamped_atoms} atom(s) at pH {ph}"
        )
    mol.AddHydrogens(False, False)  # polarOnly=False, correctForPH=False (already applied)

    atoms_after_h = mol.NumAtoms()
    hydrogen_ratio = atoms_after_h / max(atoms_before_h, 1)

    # #region agent log
    _debug_log(
        "B",
        "preparation.py:_prepare_receptor_openbabel:after_add_hydrogens",
        "After AddHydrogens",
        {
            "num_atoms_before": atoms_before_h,
            "num_atoms_after": atoms_after_h,
            "hydrogen_ratio": round(hydrogen_ratio, 2),
        },
    )
    # #endregion

    # CRITICAL: Check for pathological hydrogen explosion
    if atoms_after_h > MAX_OUTPUT_ATOMS:
        error_msg = (
            f"Structure too large after hydrogen addition: {atoms_after_h} atoms "
            f"(limit: {MAX_OUTPUT_ATOMS}). This may indicate a corrupted or pathological structure."
        )
        logger.error(error_msg)
        # #region agent log
        _debug_log(
            "F",
            "preparation.py:_prepare_receptor_openbabel:hydrogen_explosion",
            "PATHOLOGICAL: Atom count exploded after AddHydrogens",
            {
                "atoms_before": atoms_before_h,
                "atoms_after": atoms_after_h,
                "hydrogen_ratio": round(hydrogen_ratio, 2),
                "limit": MAX_OUTPUT_ATOMS,
            },
        )
        # #endregion
        return None, None, error_msg

    # Warn if hydrogen ratio is abnormally high (typical is ~2x)
    if hydrogen_ratio > 3.0:
        logger.warning(
            f"Abnormal hydrogen ratio: {hydrogen_ratio:.1f}x "
            f"({atoms_before_h} -> {atoms_after_h} atoms). "
            "Structure may have unusual chemistry."
        )

    # #region agent log
    _debug_log(
        "C",
        "preparation.py:_prepare_receptor_openbabel:before_charges",
        "Before ComputeCharges",
        {"num_atoms": mol.NumAtoms()},
    )
    # #endregion

    # Assign Gasteiger partial charges
    charge_model = openbabel.OBChargeModel.FindType("gasteiger")
    if charge_model:
        charge_model.ComputeCharges(mol)

    # #region agent log
    _debug_log(
        "C",
        "preparation.py:_prepare_receptor_openbabel:after_charges",
        "After ComputeCharges",
        {"num_atoms": mol.NumAtoms()},
    )
    # #endregion

    # Convert to PDBQT string
    pdbqt_string = obConversion.WriteString(mol)

    if not pdbqt_string or not pdbqt_string.strip():
        return None, None, "OpenBabel produced empty PDBQT output"

    # Count atoms (ATOM/HETATM lines)
    atom_count = sum(
        1 for line in pdbqt_string.split("\n") if line.startswith(("ATOM", "HETATM"))
    )

    if atom_count == 0:
        return None, None, "No atoms in PDBQT output"

    logger.info(f"Prepared receptor with OpenBabel: {atom_count} atoms")
    return pdbqt_string.strip(), atom_count, None


def _filter_pdb_content(
    pdb_content: str,
    remove_water: bool = True,
    remove_heteroatoms: bool = False,
) -> str:
    """Filter PDB content to remove water and/or heteroatoms.

    Water is governed by ``remove_water`` alone. It is written as ``HETATM``,
    so folding it into ``remove_heteroatoms`` would mean
    ``remove_water=False, remove_heteroatoms=True`` silently discards the very
    waters the caller asked to keep -- and silently is the problem: the
    receptor still prepares, still docks, and still returns a score. Keeping a
    structural water is a deliberate act (see the note on waters in
    ``api.graph.workflows.pocket``), so the flag that names it decides it.
    """
    water_residues = {"HOH", "WAT", "H2O", "TIP", "TIP3", "SPC", "DOD"}
    output_lines = []

    for line in pdb_content.split("\n"):
        record_type = line[:6].strip() if len(line) >= 6 else ""

        # Always keep non-coordinate records
        if record_type not in ("ATOM", "HETATM"):
            output_lines.append(line)
            continue

        # Parse residue name (columns 18-20, 0-indexed 17:20)
        residue_name = line[17:20].strip() if len(line) >= 20 else ""

        is_water = residue_name in water_residues

        # Skip water if requested
        if remove_water and is_water:
            continue

        # Skip heteroatoms if requested. Water is excluded from this rule and
        # answers to remove_water above.
        if remove_heteroatoms and record_type == "HETATM" and not is_water:
            continue

        output_lines.append(line)

    return "\n".join(output_lines)


def _prepare_receptor_fallback(
    pdb_content: str,
    remove_water: bool = True,
    remove_heteroatoms: bool = False,
    ph: float = 7.4,
) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """Fallback receptor preparation when OpenBabel is not available.

    Uses RDKit for basic conversion. Less robust than OpenBabel but
    provides a working fallback.
    """
    # Filter PDB content
    if remove_water or remove_heteroatoms:
        pdb_content = _filter_pdb_content(pdb_content, remove_water, remove_heteroatoms)

    # Use RDKit to parse and re-export
    # Write to temp file for RDKit
    with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False) as f:
        f.write(pdb_content)
        temp_pdb = f.name

    try:
        mol = Chem.MolFromPDBFile(temp_pdb, removeHs=False)
        if mol is None:
            return None, None, "RDKit failed to parse PDB content"

        # Add hydrogens
        mol = Chem.AddHs(mol, addCoords=True)

        # Compute Gasteiger charges
        AllChem.ComputeGasteigerCharges(mol)

        # Generate PDBQT manually with proper formatting
        pdbqt_lines = []
        conf = mol.GetConformer()

        atom_type_map = {
            6: "C",
            7: "N",
            8: "O",
            16: "S",
            1: "H",
            15: "P",
            9: "F",
            17: "Cl",
            35: "Br",
            53: "I",
            26: "Fe",
            30: "Zn",
            12: "Mg",
            20: "Ca",
        }

        for i, atom in enumerate(mol.GetAtoms()):
            pos = conf.GetAtomPosition(i)
            atomic_num = atom.GetAtomicNum()

            # Get atom type
            atom_type = atom_type_map.get(atomic_num, "C")

            # Refine atom type for H-bonding
            if atomic_num == 8:
                atom_type = "OA"  # Oxygen acceptor
            elif atomic_num == 7:
                if atom.GetTotalNumHs() < 3:
                    atom_type = "NA"  # Nitrogen acceptor
            elif atomic_num == 1:
                for neighbor in atom.GetNeighbors():
                    if neighbor.GetAtomicNum() in (7, 8):
                        atom_type = "HD"  # Hydrogen donor
                        break
            elif atomic_num == 16:
                atom_type = "SA"  # Sulfur acceptor

            # Get charge
            try:
                charge = float(atom.GetProp("_GasteigerCharge"))
                if not (-10 < charge < 10):
                    charge = 0.0
            except (KeyError, ValueError):
                charge = 0.0

            # Get atom info from RDKit
            pdb_info = atom.GetPDBResidueInfo()
            if pdb_info:
                atom_name = pdb_info.GetName()
                res_name = pdb_info.GetResidueName()
                chain_id = pdb_info.GetChainId()
                res_num = pdb_info.GetResidueNumber()
            else:
                atom_name = atom.GetSymbol()
                res_name = "UNK"
                chain_id = "A"
                res_num = 1

            # Format PDBQT line - must follow exact column spec
            # OpenBabel format: charge is right-justified, no trailing space before atom type
            line = (
                f"ATOM  {i + 1:5d} {atom_name:4s} {res_name:3s} {chain_id:1s}{res_num:4d}    "
                f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    {charge:+.3f} {atom_type:>2s}"
            )
            pdbqt_lines.append(line)

        pdbqt_lines.append("END")
        pdbqt_string = "\n".join(pdbqt_lines)

        logger.info(
            f"Prepared receptor with RDKit fallback: {len(pdbqt_lines) - 1} atoms"
        )
        return pdbqt_string, len(pdbqt_lines) - 1, None

    finally:
        Path(temp_pdb).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Flexible receptor preparation (Meeko Polymer)
# ---------------------------------------------------------------------------

_FLEX_RES_PATTERNS = (
    # "A:TYR:242" or "A:TYR:242A"
    re.compile(r"^([A-Za-z0-9]):[A-Za-z]{3}:(-?\d+[A-Za-z]?)$"),
    # "A:242" or "A:242A"
    re.compile(r"^([A-Za-z0-9]):(-?\d+[A-Za-z]?)$"),
    # "A/TYR242" or "A/TYR242A" or "A:TYR242"
    re.compile(r"^([A-Za-z0-9])[/ :][A-Za-z]{3}(-?\d+[A-Za-z]?)$"),
    # "A/242" or "A/242A"
    re.compile(r"^([A-Za-z0-9])/(-?\d+[A-Za-z]?)$"),
)


def normalize_flex_residue(spec: str) -> str:
    """Normalize residue specs ('A:242', 'A/TYR242', 'A/242', 'A:TYR:242') to Meeko 'A:242'."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Empty flexible residue specification")
    for pat in _FLEX_RES_PATTERNS:
        m = pat.match(cleaned)
        if m:
            chain, resnum = m.group(1), m.group(2)
            return f"{chain}:{resnum}"
    raise ValueError(
        f"Unrecognized flexible residue specification {spec!r}; "
        "expected 'A:242', 'A/TYR242', 'A/242', or 'A:TYR:242'."
    )


def _sort_pdb_by_residue(pdb_text: str) -> str:
    """Group ATOM/HETATM lines contiguously by (chain, resnum+icode, resname).

    OpenBabel appends all added hydrogens at the end of the PDB, which breaks
    Meeko's ``Polymer.from_pdb_string`` with an interrupted-residue error.
    Sorting contiguously preserves residue order while keeping each residue's
    hydrogens beside its heavy atoms.
    """
    groups: OrderedDict[Tuple[str, str, str], list[str]] = OrderedDict()
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        if len(line) < 27:
            continue
        key = (line[21:22], line[22:27], line[17:20])
        groups.setdefault(key, []).append(line)

    out_lines: list[str] = []
    serial = 0
    for res_lines in groups.values():
        for line in res_lines:
            serial += 1
            out_lines.append(f"{line[:6]}{serial:5d}{line[11:]}")
    out_lines.append("END")
    return "\n".join(out_lines) + "\n"


def _add_hydrogens_pdb_openbabel(pdb_content: str, ph: float = 7.4) -> str:
    """Protonate a protein PDB via OpenBabel while preserving exact PDB residue metadata.

    OpenBabel's PDB writer can wipe residue names/numbers to ``UNL 1`` or
    append added hydrogens at the end of the file (causing Meeko's
    ``Polymer.from_pdb_string`` to fail with interrupted residues). This helper
    uses OpenBabel solely to place pH-appropriate hydrogens, then assigns every
    added hydrogen to its bonded heavy atom's original ``(chain, resnum, icode,
    resname)`` and emits residue-contiguous PDB lines.
    """
    from openbabel import openbabel

    # Capture original PDB metadata for every input ATOM/HETATM line in order.
    orig_atoms: list[dict[str, str]] = []
    clean_input_lines: list[str] = []
    for line in pdb_content.splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 54:
            orig_atoms.append({
                "record": line[:6],
                "name": line[12:16],
                "altloc": line[16:17],
                "resname": line[17:20],
                "chain": line[21:22],
                "resnum": line[22:26],
                "icode": line[26:27],
                "elem": (line[76:78].strip() if len(line) >= 78 else "").strip(),
            })
            clean_input_lines.append(line)
        elif line.startswith(("TER", "END")):
            clean_input_lines.append(line)

    obc = openbabel.OBConversion()
    obc.SetInAndOutFormats("pdb", "pdb")
    mol = openbabel.OBMol()
    if not obc.ReadString(mol, "\n".join(clean_input_lines) + "\n"):
        raise ValueError("OpenBabel failed to parse PDB content for flexible prep")

    n_input = mol.NumAtoms()
    mol.CorrectForPH(ph)
    clamped = _clamp_overprotonated_implicit_h(mol)
    if clamped:
        logger.debug("Clamped over-protonated implicit H on %d atom(s) at pH %.1f", clamped, ph)
    mol.AddHydrogens(False, False)

    # Fallback: if OpenBabel dropped/altered input atom count, use its PDB string directly.
    if n_input != len(orig_atoms):
        return _sort_pdb_by_residue(obc.WriteString(mol))

    # Map every residue key -> list of formatted PDB lines (heavy atoms + bonded H atoms).
    groups: OrderedDict[Tuple[str, str, str, str], list[str]] = OrderedDict()
    h_counts: dict[Tuple[str, str, str, str], int] = {}

    for idx in range(1, mol.NumAtoms() + 1):
        atom = mol.GetAtom(idx)
        x, y, z = atom.GetX(), atom.GetY(), atom.GetZ()
        if idx <= n_input:
            meta = orig_atoms[idx - 1]
            elem = meta["elem"] or openbabel.GetSymbol(atom.GetAtomicNum())
            atom_name = meta["name"]
            record = meta["record"]
            resname = meta["resname"]
            chain = meta["chain"]
            resnum = meta["resnum"]
            icode = meta["icode"]
        else:
            # Newly added hydrogen: inherit residue from its bonded heavy atom.
            parent_meta = None
            for nbr in openbabel.OBAtomAtomIter(atom):
                nbr_idx = nbr.GetIdx()
                if 1 <= nbr_idx <= n_input:
                    parent_meta = orig_atoms[nbr_idx - 1]
                    break
            if parent_meta is None:
                continue
            # Never protonate a protein backbone carbonyl oxygen ("O") — at clipped
            # pocket boundaries without OXT, OpenBabel can add a spurious H onto C=O
            # causing RDKit valence errors in Meeko Polymer.
            if parent_meta["name"].strip() == "O":
                continue
            elem = openbabel.GetSymbol(atom.GetAtomicNum())
            res_key_tmp = (
                parent_meta["chain"],
                parent_meta["resnum"],
                parent_meta["icode"],
                parent_meta["resname"],
            )
            h_counts[res_key_tmp] = h_counts.get(res_key_tmp, 0) + 1
            h_idx = h_counts[res_key_tmp]
            atom_name = f" H{h_idx:<2d}"[:4]
            record = parent_meta["record"]
            resname = parent_meta["resname"]
            chain = parent_meta["chain"]
            resnum = parent_meta["resnum"]
            icode = parent_meta["icode"]

        res_key = (chain, resnum, icode, resname)
        pdb_line = (
            f"{record:6s}{0:5d} {atom_name:4s} {resname:3s} {chain:1s}{resnum:4s}{icode:1s}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}"
        )
        groups.setdefault(res_key, []).append(pdb_line)

    out_lines: list[str] = []
    serial = 0
    for res_lines in groups.values():
        for line in res_lines:
            serial += 1
            out_lines.append(f"{line[:6]}{serial:5d}{line[11:]}")
    out_lines.append("END")
    return "\n".join(out_lines) + "\n"


def prepare_receptor_flex(
    pdb_content: str,
    flex_residues: Sequence[str],
    remove_water: bool = True,
    remove_heteroatoms: bool = False,
    ph: float = 7.4,
) -> Tuple[Optional[str], Optional[str], Optional[int], Optional[str]]:
    """Prepare a receptor split into rigid + flexible side-chain PDBQT via Meeko Polymer.

    Returns ``(rigid_pdbqt, flex_pdbqt, num_atoms, error)``.
    """
    try:
        normalized = [normalize_flex_residue(r) for r in flex_residues]
    except ValueError as exc:
        return None, None, None, str(exc)

    if not normalized:
        rigid, n_atoms, err = prepare_receptor(
            pdb_content,
            remove_water=remove_water,
            remove_heteroatoms=remove_heteroatoms,
            ph=ph,
        )
        return rigid, None, n_atoms, err

    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy, Polymer, ResidueChemTemplates

        filtered = (
            _filter_pdb_content(pdb_content, remove_water, remove_heteroatoms)
            if (remove_water or remove_heteroatoms)
            else pdb_content
        )
        protein_lines: list[str] = []
        hetatm_lines: list[str] = []
        for line in filtered.splitlines():
            if line.startswith("ATOM"):
                protein_lines.append(line)
            elif line.startswith("HETATM"):
                hetatm_lines.append(line)
            elif line.startswith(("TER", "END")):
                protein_lines.append(line)

        if not any(line.startswith("ATOM") for line in protein_lines):
            return None, None, None, "Receptor PDB contains no protein ATOM records for flexible prep"

        # Keep primary conformation only (blank or 'A' altloc) and clear altloc
        # indicator so Meeko's RDKit residue builder never encounters duplicate atoms.
        clean_protein_lines: list[str] = []
        n_atom = 0
        n_hyd = 0
        for line in protein_lines:
            if line.startswith("ATOM") and len(line) >= 54:
                alt = line[16:17]
                if alt not in (" ", "A"):
                    continue
                if alt == "A":
                    line = line[:16] + " " + line[17:]
                n_atom += 1
                elem = line[76:78].strip() if len(line) >= 78 else ""
                aname = line[12:16].strip()
                if elem.upper() == "H" or (not elem and aname.startswith("H")):
                    n_hyd += 1
            clean_protein_lines.append(line)

        protein_pdb = "\n".join(clean_protein_lines) + "\nEND\n"
        has_explicit_h = n_atom > 0 and (n_hyd / n_atom) >= 0.1
        if has_explicit_h:
            sorted_pdb = _sort_pdb_by_residue(protein_pdb)
        else:
            protonated_pdb = _add_hydrogens_pdb_openbabel(protein_pdb, ph=ph)
            sorted_pdb = _sort_pdb_by_residue(protonated_pdb)

        mk_prep = MoleculePreparation()
        chem_templates = ResidueChemTemplates.create_from_defaults()
        polymer = Polymer.from_pdb_string(
            sorted_pdb,
            chem_templates=chem_templates,
            mk_prep=mk_prep,
            allow_bad_res=True,
        )

        valid_ids = set(polymer.get_valid_monomers().keys())
        missing = [rid for rid in normalized if rid not in valid_ids]
        if missing:
            sample = ", ".join(sorted(valid_ids)[:10])
            return (
                None,
                None,
                None,
                f"Flexible residue(s) not found in receptor polymer: {', '.join(missing)}. "
                f"Available residues include: {sample}",
            )

        for rid in normalized:
            polymer.flexibilize_sidechain(rid, mk_prep)

        rigid_pdbqt, flex_dict = PDBQTWriterLegacy.write_from_polymer(polymer)
        if not flex_dict:
            return (
                None,
                None,
                None,
                f"None of the requested flexible residue(s) ({', '.join(normalized)}) "
                "had rotatable side-chain torsions (e.g. GLY/ALA/PRO cannot be flexibilized).",
            )

        # Preserve any retained waters / cofactors from HETATM lines alongside
        # the Meeko rigid protein receptor.
        if hetatm_lines:
            het_pdb = "\n".join(hetatm_lines) + "\nEND\n"
            het_pdbqt, _het_atoms, het_err = _prepare_receptor_openbabel(
                het_pdb,
                remove_water=False,
                remove_heteroatoms=False,
                ph=ph,
            )
            if not het_err and het_pdbqt:
                extra = [
                    line
                    for line in het_pdbqt.splitlines()
                    if line.startswith(("ATOM", "HETATM"))
                ]
                if extra:
                    rigid_pdbqt = rigid_pdbqt.rstrip("\n") + "\n" + "\n".join(extra) + "\n"

        flex_pdbqt = "\n".join(
            block.rstrip("\n") for block in flex_dict.values() if block.strip()
        ) + "\n"
        atom_count = sum(
            1
            for text in (rigid_pdbqt, flex_pdbqt)
            for line in text.splitlines()
            if line.startswith(("ATOM", "HETATM"))
        )
        logger.info(
            "Prepared flexible receptor (%s): %d rigid+flex atoms, %d flex residue(s)",
            ", ".join(normalized),
            atom_count,
            len(flex_dict),
        )
        return rigid_pdbqt, flex_pdbqt, atom_count, None
    except Exception as exc:
        logger.exception("Flexible receptor preparation failed")
        return None, None, None, f"Flexible receptor preparation failed: {exc}"


# ---------------------------------------------------------------------------
# Ligand ionization, tautomer enumeration, and deterministic 3D embedding
# ---------------------------------------------------------------------------


def smiles_seed(smiles: str, base_seed: int = DEFAULT_SEED) -> int:
    """Derive a deterministic positive 31-bit seed from canonical SMILES + base seed.

    Ensures the same compound embeds to the exact same starting conformer across
    paired receptors (e.g. PGK2 vs PGK1) regardless of library ordering or chunking.
    """
    mol = Chem.MolFromSmiles(smiles)
    canon = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True) if mol is not None else smiles.strip()
    digest = int(hashlib.sha256(canon.encode("utf-8")).hexdigest()[:8], 16)
    seed = (digest ^ (int(base_seed) & 0x7FFFFFFF)) & 0x7FFFFFFF
    return seed or 1


def _dimorphite_protonate(
    smiles: str,
    ph_min: float,
    ph_max: float,
    *,
    precision: float = 1.0,
    max_variants: int = 8,
) -> list[str]:
    """Call dimorphite_dl supporting both v2 (`protonate_smiles`) and v1 (`DimorphiteDL`)."""
    try:
        import dimorphite_dl
    except ImportError:
        logger.warning("dimorphite_dl not installed; keeping input protonation state")
        return [smiles]

    try:
        if hasattr(dimorphite_dl, "protonate_smiles"):
            variants = dimorphite_dl.protonate_smiles(
                smiles,
                ph_min=ph_min,
                ph_max=ph_max,
                precision=precision,
                max_variants=max_variants,
            )
            return list(variants) if variants else [smiles]
        if hasattr(dimorphite_dl, "DimorphiteDL"):
            runner = dimorphite_dl.DimorphiteDL(
                min_ph=ph_min,
                max_ph=ph_max,
                pka_precision=precision,
                max_variants=max_variants,
            )
            variants = runner.protonate(smiles)
            return list(variants) if variants else [smiles]
    except Exception as exc:
        logger.warning("dimorphite_dl protonation failed for %r: %s", smiles, exc)
    return [smiles]


def _canonical_smiles(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


_STRONG_PHENOL_EWG_SMARTS = tuple(
    Chem.MolFromSmarts(p)
    for p in (
        "[$([N+](=O)[O-]),$([N](=O)=O)]",  # nitro
        "[C]#[N]",                         # cyano
        "[S](=O)(=O)",                     # sulfonyl / sulfonate / sulfonamide
        "[C](F)(F)",                       # CF3 / CF2
    )
)
_VINYLOGOUS_ENOLATE_SMARTS = Chem.MolFromSmarts("[O,S]=[#6;r]~[#6;r]~[#6;r]-[O-;H0]")


def _restore_unactivated_phenoxides(smiles: str, ph: float) -> str:
    """Guard against dimorphite_dl's broad Phenol SMARTS (mean pKa 7.07, SD 3.28).

    dimorphite_dl 2.x fits its generic ``Phenol`` rule to a training set mixing
    nitrophenols (pKa ~7.1) with plain phenols (pKa ~10.0), so at physiological
    pH (7.4) it erroneously deprotonates catechols (dopamine), resorcinols
    (HSP90 inhibitors), biaryl phenols, and simple monohalophenols. At ``ph <= 8.5``,
    restore aromatic ``[c]-[O-]`` to ``[c]-[OH]`` unless that ring carries a
    strong electron-withdrawing substituent (nitro, cyano, sulfonyl, CF3, >=2
    ring halogens, cationic ring heteroatom, or vinylogous enolate).
    """
    if ph > 8.5:
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles

    rw = Chem.RWMol(mol)
    ring_info = rw.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    vinylogous_atoms: set[int] = set()
    if _VINYLOGOUS_ENOLATE_SMARTS is not None:
        for match in rw.GetSubstructMatches(_VINYLOGOUS_ENOLATE_SMARTS):
            vinylogous_atoms.add(match[-1])

    ewg_atoms: set[int] = set()
    for pat in _STRONG_PHENOL_EWG_SMARTS:
        if pat is None:
            continue
        for match in rw.GetSubstructMatches(pat):
            ewg_atoms.update(match)

    changed = False
    for atom in rw.GetAtoms():
        if (
            atom.GetAtomicNum() != 8
            or atom.GetFormalCharge() != -1
            or atom.GetDegree() != 1
        ):
            continue
        nbr = atom.GetNeighbors()[0]
        if not (nbr.GetIsAromatic() and nbr.GetAtomicNum() == 6):
            continue
        if atom.GetIdx() in vinylogous_atoms:
            continue

        # Inspect every aromatic ring containing the ipso carbon.
        ipso_idx = nbr.GetIdx()
        activated = False
        for ring in atom_rings:
            if ipso_idx not in ring:
                continue
            if not all(rw.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                continue
            ring_set = set(ring)
            halogen_count = 0
            for r_idx in ring:
                r_atom = rw.GetAtomWithIdx(r_idx)
                if r_atom.GetFormalCharge() > 0:
                    activated = True
                    break
                for sub in r_atom.GetNeighbors():
                    s_idx = sub.GetIdx()
                    if s_idx in ring_set or s_idx == atom.GetIdx():
                        continue
                    if s_idx in ewg_atoms:
                        activated = True
                        break
                    if sub.GetAtomicNum() in (9, 17, 35, 53):
                        halogen_count += 1
                if activated:
                    break
            if activated or halogen_count >= 2:
                activated = True
                break

        if not activated:
            atom.SetFormalCharge(0)
            atom.SetNumExplicitHs(1)
            changed = True

    if not changed:
        return smiles
    try:
        out_mol = rw.GetMol()
        Chem.SanitizeMol(out_mol)
        return Chem.MolToSmiles(out_mol, isomericSmiles=True, canonical=True)
    except Exception:
        return smiles


def enumerate_ligand_states(
    smiles: str,
    *,
    ph: float = 7.4,
    pka_range: float = 0.5,
    enumerate_tautomers: bool = True,
    max_states: int = 1,
) -> list[str]:
    """Enumerate physiologically relevant protonation & tautomer states at ``ph``.

    When ``max_states == 1`` (the default), returns ``[dominant_smiles]`` at the
    target pH (exact pH window queried first so the dominant species at pH 7.4 is
    always first, e.g. carboxylate ``-1`` for acids and ammonium ``+1`` for
    aliphatic amines). When ``max_states > 1``, returns up to ``max_states``
    unique microstates within ``[ph - pka_range, ph + pka_range]`` plus
    enumerated tautomers.
    """
    base_canon = _canonical_smiles(smiles)
    if base_canon is None:
        return [smiles]

    # Query exact pH first so the dominant state at `ph` takes rank 0.
    narrow = _dimorphite_protonate(
        base_canon,
        ph_min=ph,
        ph_max=ph,
        precision=0.5,
        max_variants=max(4, max_states),
    )
    candidates: list[str] = list(narrow)
    if max_states > 1:
        wide = _dimorphite_protonate(
            base_canon,
            ph_min=max(0.0, ph - pka_range),
            ph_max=min(14.0, ph + pka_range),
            precision=1.0,
            max_variants=max(8, max_states * 2),
        )
        candidates.extend(wide)

    ordered: list[str] = []
    seen: set[str] = set()
    for smi in candidates:
        fixed = _restore_unactivated_phenoxides(smi, ph)
        canon = _canonical_smiles(fixed)
        if canon and canon not in seen:
            seen.add(canon)
            ordered.append(canon)

    if not ordered:
        ordered = [base_canon]
        seen.add(base_canon)

    if enumerate_tautomers:
        try:
            from rdkit.Chem.MolStandardize import rdMolStandardize

            enumerator = rdMolStandardize.TautomerEnumerator()
            enumerator.SetMaxTautomers(max(8, max_states * 4))
            enumerator.SetReassignStereo(False)
            if max_states == 1:
                mol = Chem.MolFromSmiles(ordered[0])
                if mol is not None:
                    canon_taut = enumerator.Canonicalize(mol)
                    taut_smi = Chem.MolToSmiles(canon_taut, isomericSmiles=True, canonical=True)
                    # Only replace if the formal charge (set by dimorphite_dl) is preserved.
                    if Chem.GetFormalCharge(canon_taut) == Chem.GetFormalCharge(mol):
                        ordered[0] = taut_smi
            else:
                expanded: list[str] = list(ordered)
                for smi in list(ordered):
                    if len(expanded) >= max_states:
                        break
                    mol = Chem.MolFromSmiles(smi)
                    if mol is None:
                        continue
                    orig_charge = Chem.GetFormalCharge(mol)
                    for taut in enumerator.Enumerate(mol):
                        if len(expanded) >= max_states:
                            break
                        if Chem.GetFormalCharge(taut) != orig_charge:
                            continue
                        t_smi = Chem.MolToSmiles(taut, isomericSmiles=True, canonical=True)
                        if t_smi not in seen:
                            seen.add(t_smi)
                            expanded.append(t_smi)
                ordered = expanded
        except Exception as exc:
            logger.debug("Tautomer enumeration skipped: %s", exc)

    return ordered[: max(1, int(max_states))]


def _embed_3d_deterministic(mol: Chem.Mol, seed: int = DEFAULT_SEED) -> Optional[Chem.Mol]:
    """Add hydrogens, embed a deterministic 3D conformer via ETKDGv3, and MMFF-relax."""
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    if seed is not None and int(seed) > 0:
        params.randomSeed = int(seed)
    result = AllChem.EmbedMolecule(mol_h, params)
    if result == -1:
        params_rand = AllChem.ETKDGv3()
        params_rand.useRandomCoords = True
        if seed is not None and int(seed) > 0:
            params_rand.randomSeed = int(seed)
        result = AllChem.EmbedMolecule(mol_h, params_rand)
        if result == -1:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
    except Exception:
        pass
    return mol_h


def _mol_to_pdbqt(
    mol: Chem.Mol,
    *,
    hydrate: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """Convert an RDKit 3D Mol with hydrogens to PDBQT via Meeko (or fallbacks)."""
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        preparator = MoleculePreparation(hydrate=hydrate)
        mol_setups = preparator.prepare(mol)
        if mol_setups:
            pdbqt_string, is_ok, error_msg = PDBQTWriterLegacy.write_string(mol_setups[0])
            if not is_ok:
                logger.warning("Meeko warning: %s", error_msg)
            if pdbqt_string:
                return pdbqt_string, None
        logger.warning("Meeko returned no setups")
    except ImportError:
        if hydrate:
            return None, "Meeko is required for hydrated (W-atom) ligand preparation"
        logger.warning("Meeko not available, using fallback PDBQT generation")
    except Exception as exc:
        if hydrate:
            return None, f"Meeko hydrated ligand preparation failed: {exc}"
        logger.warning("Meeko preparation failed, using fallback: %s", exc)

    if hydrate:
        return None, "Meeko returned no hydrated PDBQT setup"

    try:
        pdbqt_string = _prepare_ligand_openbabel(mol)
        if pdbqt_string:
            return pdbqt_string, None
    except Exception as exc:
        logger.warning("OpenBabel ligand prep failed: %s", exc)

    pdbqt_string = _generate_simple_pdbqt(mol)
    if pdbqt_string:
        return pdbqt_string, None
    return None, "Failed to generate PDBQT"


def prepare_ligand_states(
    sdf_content: Optional[str] = None,
    smiles: Optional[str] = None,
    *,
    add_hydrogens: bool = True,
    ph: float = 7.4,
    ionize: bool = True,
    enumerate_states: bool = False,
    max_states: int = 4,
    seed: int = DEFAULT_SEED,
    hydrate: bool = False,
    preserve_pose: bool = False,
) -> Tuple[list[dict[str, Any]], Optional[str]]:
    """Prepare one or more protonation/tautomer ligand states as PDBQT + matching SDF.

    When ``preserve_pose=True`` (used by ``local`` / ``score`` modes) or
    ``ionize=False``, the input structure and its protonation state are kept
    untouched. When ``ionize=True``, ``dimorphite_dl`` + RDKit
    ``TautomerEnumerator`` determine the pH-appropriate microspecies; if a
    supplied SDF already matches the target microstate, its 3D coordinates are
    preserved without re-embedding.
    """
    base_mol: Optional[Chem.Mol] = None
    has_input_3d = False
    if sdf_content:
        base_mol = Chem.MolFromMolBlock(sdf_content, removeHs=False)
        if base_mol is None:
            return [], "Failed to parse SDF content"
        has_input_3d = base_mol.GetNumConformers() > 0
    elif smiles:
        base_mol = Chem.MolFromSmiles(smiles)
        if base_mol is None:
            return [], f"Failed to parse SMILES: {smiles}"
    else:
        return [], "Either sdf_content or smiles must be provided"

    input_smiles = Chem.MolToSmiles(
        Chem.RemoveHs(base_mol), isomericSmiles=True, canonical=True
    )

    if ionize and not preserve_pose:
        n_states = max(1, int(max_states)) if enumerate_states else 1
        target_smiles = enumerate_ligand_states(
            input_smiles,
            ph=ph,
            enumerate_tautomers=True,
            max_states=n_states,
        )
    else:
        target_smiles = [input_smiles]

    prepared_states: list[dict[str, Any]] = []
    last_error: Optional[str] = None

    for idx, state_smi in enumerate(target_smiles):
        if has_input_3d and state_smi == input_smiles:
            state_mol = Chem.Mol(base_mol)
            if add_hydrogens:
                state_mol = Chem.AddHs(state_mol, addCoords=True)
        else:
            parsed = Chem.MolFromSmiles(state_smi)
            if parsed is None:
                last_error = f"Failed to parse enumerated state SMILES: {state_smi}"
                continue
            state_seed = (
                smiles_seed(state_smi, base_seed=seed)
                if (seed is not None and int(seed) > 0)
                else 0
            )
            embedded = _embed_3d_deterministic(parsed, seed=state_seed)
            if embedded is None:
                last_error = f"Failed to generate 3D coordinates for state {state_smi}"
                continue
            state_mol = embedded

        num_atoms = state_mol.GetNumAtoms()
        num_rotatable = rdMolDescriptors.CalcNumRotatableBonds(state_mol)
        formal_charge = int(Chem.GetFormalCharge(state_mol))
        state_sdf = Chem.MolToMolBlock(state_mol)
        pdbqt, err = _mol_to_pdbqt(state_mol, hydrate=hydrate)
        if err or not pdbqt:
            last_error = err or "Empty PDBQT"
            continue

        prepared_states.append({
            "state_index": idx,
            "smiles": state_smi,
            "formal_charge": formal_charge,
            "sdf": state_sdf,
            "pdbqt": pdbqt,
            "num_atoms": num_atoms,
            "num_rotatable_bonds": num_rotatable,
        })

    if not prepared_states:
        return [], last_error or "Ligand preparation failed for all microstates"
    return prepared_states, None


def prepare_ligand(
    sdf_content: Optional[str] = None,
    smiles: Optional[str] = None,
    add_hydrogens: bool = True,
    ph: float = 7.4,
    *,
    ionize: Optional[bool] = None,
    hydrate: bool = False,
    seed: int = DEFAULT_SEED,
) -> Tuple[Optional[str], Optional[int], Optional[int], Optional[str]]:
    """Convert SDF/SMILES to PDBQT format for ligand using Meeko.

    Meeko is the preferred tool for ligand preparation as it handles:
    - Torsion tree generation for flexible bonds
    - Proper AutoDock atom typing
    - Gasteiger partial charges
    - Optional hydrated docking spherical ``W`` atoms (``hydrate=True``)

    Args:
        sdf_content: SDF/MOL format string of the ligand.
        smiles: SMILES string (alternative, will generate 3D coords).
        add_hydrogens: Add hydrogens to the molecule.
        ph: pH for protonation state (applied when ``ionize`` is active).
        ionize: Enumerate the dominant pH protonation/tautomer state via
            ``dimorphite_dl`` before PDBQT generation. When ``None`` (default),
            defaults to ``True`` for SMILES inputs and ``False`` for pre-posed
            3D SDF inputs so supplied 3D coordinates/protonation are preserved.
        hydrate: Attach Forli & Olson spherical ``W`` pseudo-atoms via Meeko.
        seed: Random seed for deterministic ETKDGv3 embedding from SMILES.

    Returns:
        Tuple of (pdbqt_string, num_atoms, num_rotatable_bonds, error_message).
        On success: (pdbqt, atom_count, rot_bonds, None)
        On failure: (None, None, None, error_message)
    """
    effective_ionize = ionize if ionize is not None else (smiles is not None and not sdf_content)
    try:
        states, error = prepare_ligand_states(
            sdf_content=sdf_content,
            smiles=smiles,
            add_hydrogens=add_hydrogens,
            ph=ph,
            ionize=effective_ionize,
            enumerate_states=False,
            max_states=1,
            seed=seed,
            hydrate=hydrate,
            preserve_pose=not effective_ionize,
        )
        if error or not states:
            return None, None, None, error or "Ligand preparation failed"
        first = states[0]
        logger.info(
            "Prepared ligand: %d atoms, %d rotatable bonds (charge=%+d, hydrate=%s)",
            first["num_atoms"],
            first["num_rotatable_bonds"],
            first["formal_charge"],
            hydrate,
        )
        return first["pdbqt"], first["num_atoms"], first["num_rotatable_bonds"], None
    except Exception as e:
        logger.exception("Failed to prepare ligand")
        return None, None, None, f"Ligand preparation failed: {str(e)}"


def count_rotatable_bonds(sdf_content: str) -> int:
    """Count rotatable bonds in a molecule from its SDF content.

    Uses RDKit's ``CalcNumRotatableBonds`` which implements the standard
    Lipinski definition (single, non-ring, non-terminal bonds connecting
    non-hydrogen atoms).

    Args:
        sdf_content: SDF/MOL block string.

    Returns:
        Number of rotatable bonds.

    Raises:
        ValueError: If the SDF content cannot be parsed.
    """
    mol = Chem.MolFromMolBlock(sdf_content, removeHs=False)
    if mol is None:
        raise ValueError("Failed to parse SDF content for rotatable bond count")
    return rdMolDescriptors.CalcNumRotatableBonds(mol)


def prepare_ligand_rigid(mol, *, hydrate: bool = False) -> Tuple[Optional[str], Optional[str]]:
    """Prepare a rigid PDBQT for a single-conformer RDKit molecule.

    Uses Meeko (preferred) or OpenBabel for proper AutoDock atom typing
    and Gasteiger charge assignment, then flattens the torsion tree to
    produce a rigid PDBQT with ``TORSDOF 0`` and zero active torsions.

    Args:
        mol: RDKit Mol with 3D coordinates and explicit hydrogens.
        hydrate: Attach Meeko spherical ``W`` water pseudo-atoms.

    Returns:
        Tuple of (pdbqt_string, error_message).
        On success: (pdbqt, None).
        On failure: (None, error_message).
    """
    try:
        if mol.GetNumConformers() == 0:
            return None, "Molecule has no 3D conformer"

        flexible_pdbqt = None

        try:
            from meeko import MoleculePreparation, PDBQTWriterLegacy

            preparator = MoleculePreparation(hydrate=hydrate)
            mol_setups = preparator.prepare(mol)
            if mol_setups:
                pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(mol_setups[0])
                if pdbqt_str:
                    flexible_pdbqt = pdbqt_str
                    logger.debug("Rigid prep: atom types via Meeko")
        except ImportError:
            if hydrate:
                return None, "Meeko is required for hydrated ligand preparation"
            logger.debug("Rigid prep: Meeko unavailable, trying OpenBabel")
        except Exception as exc:
            if hydrate:
                return None, f"Meeko hydrated rigid prep failed: {exc}"
            logger.debug(f"Rigid prep: Meeko failed ({exc}), trying OpenBabel")

        if flexible_pdbqt is None and not hydrate:
            try:
                flexible_pdbqt = _prepare_ligand_openbabel(mol)
                if flexible_pdbqt:
                    logger.debug("Rigid prep: atom types via OpenBabel")
            except Exception as exc:
                logger.debug(f"Rigid prep: OpenBabel failed ({exc})")

        if flexible_pdbqt is None:
            return None, "Neither Meeko nor OpenBabel could produce PDBQT"

        rigid_pdbqt = _flatten_pdbqt_to_rigid(flexible_pdbqt)
        if rigid_pdbqt:
            return rigid_pdbqt, None
        return None, "Failed to flatten PDBQT to rigid format"
    except Exception as e:
        logger.exception("Rigid ligand preparation failed")
        return None, f"Rigid ligand preparation failed: {str(e)}"


def _flatten_pdbqt_to_rigid(pdbqt: str) -> Optional[str]:
    """Flatten a flexible PDBQT into a rigid one (zero active torsions).

    Preserves Meeko ``REMARK SMILES`` / ``SMILES IDX`` / ``H PARENT`` lines so
    ``poses.pose_to_sdf`` can reconstruct exact chemistry, strips
    BRANCH/ENDBRANCH/ROOT/ENDROOT keywords, keeps ATOM/HETATM lines, and wraps
    them in a single ROOT block with ``TORSDOF 0``.
    """
    remark_lines = [
        line
        for line in pdbqt.split("\n")
        if line.startswith(("REMARK SMILES", "REMARK H PARENT"))
    ]
    atom_lines = [
        line for line in pdbqt.split("\n") if line.startswith(("ATOM", "HETATM"))
    ]
    if not atom_lines:
        return None
    return "\n".join(remark_lines + ["ROOT"] + atom_lines + ["ENDROOT", "TORSDOF 0"])


def _prepare_ligand_openbabel(mol) -> Optional[str]:
    """Prepare ligand using OpenBabel (secondary option after Meeko)."""
    try:
        from openbabel import openbabel

        # Export RDKit mol to SDF string
        sdf_string = Chem.MolToMolBlock(mol)

        # Convert using OpenBabel
        obConversion = openbabel.OBConversion()
        obConversion.SetInAndOutFormats("sdf", "pdbqt")

        ob_mol = openbabel.OBMol()
        success = obConversion.ReadString(ob_mol, sdf_string)
        if not success:
            return None

        # Assign charges
        charge_model = openbabel.OBChargeModel.FindType("gasteiger")
        if charge_model:
            charge_model.ComputeCharges(ob_mol)

        pdbqt_string = obConversion.WriteString(ob_mol)
        return pdbqt_string.strip() if pdbqt_string else None

    except ImportError:
        return None


def _generate_simple_pdbqt(mol) -> Optional[str]:
    """Generate simple PDBQT without torsion tree (last resort fallback).

    This is a simplified conversion that doesn't handle flexible bonds
    properly, but works for rigid docking.

    Args:
        mol: RDKit molecule with 3D coordinates.

    Returns:
        PDBQT format string or None on failure.
    """
    try:
        # Compute Gasteiger charges
        AllChem.ComputeGasteigerCharges(mol)

        lines = ["ROOT"]

        conf = mol.GetConformer()

        # Atom type mapping
        atom_type_map = {
            6: "C",  # Carbon
            7: "N",  # Nitrogen (can be NA for H-bond acceptor)
            8: "O",  # Oxygen (can be OA for H-bond acceptor)
            16: "S",  # Sulfur (can be SA for H-bond acceptor)
            1: "H",  # Hydrogen (HD for polar H)
            9: "F",  # Fluorine
            17: "Cl",  # Chlorine
            35: "Br",  # Bromine
            53: "I",  # Iodine
            15: "P",  # Phosphorus
        }

        for i, atom in enumerate(mol.GetAtoms()):
            pos = conf.GetAtomPosition(i)

            # Get element and determine atom type
            atomic_num = atom.GetAtomicNum()
            base_type = atom_type_map.get(atomic_num, "C")

            # Refine atom type based on context
            atom_type = base_type

            # Oxygen: OA if can accept H-bond
            if atomic_num == 8:
                atom_type = "OA"
            # Nitrogen: NA if can accept H-bond, N otherwise
            elif atomic_num == 7:
                # Check if nitrogen has lone pairs (acceptor)
                if atom.GetTotalNumHs() < 3:
                    atom_type = "NA"
            # Hydrogen: HD if attached to N or O (donor)
            elif atomic_num == 1:
                for neighbor in atom.GetNeighbors():
                    if neighbor.GetAtomicNum() in (7, 8):
                        atom_type = "HD"
                        break
            # Sulfur: SA if can accept
            elif atomic_num == 16:
                atom_type = "SA"

            # Get partial charge
            try:
                charge = float(atom.GetProp("_GasteigerCharge"))
                if not (-10 < charge < 10):  # Sanity check
                    charge = 0.0
            except (KeyError, ValueError):
                charge = 0.0

            # Format PDBQT ATOM line - use OpenBabel-compatible format
            # The charge field should be formatted to match what Vina expects
            atom_name = atom.GetSymbol()
            line = (
                f"ATOM  {i + 1:5d} {atom_name:4s} LIG A   1    "
                f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}"
                f"  1.00  0.00    {charge:+.3f} {atom_type:>2s}"
            )
            lines.append(line)

        lines.append("ENDROOT")
        lines.append("TORSDOF 0")  # No torsions in simple mode

        return "\n".join(lines)

    except Exception as e:
        logger.exception("Failed to generate simple PDBQT")
        return None


def pdbqt_to_pdb(pdbqt_content: str) -> str:
    """Convert PDBQT back to PDB format.

    Strips Vina-specific columns (charge, atom type) and keywords
    (ROOT, ENDROOT, BRANCH, ENDBRANCH, TORSDOF).

    Args:
        pdbqt_content: PDBQT format string.

    Returns:
        PDB format string.
    """
    pdb_lines = []

    skip_keywords = {"ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF"}

    for line in pdbqt_content.split("\n"):
        # Skip Vina-specific keywords
        parts = line.split()
        if parts and parts[0] in skip_keywords:
            continue

        # Convert ATOM/HETATM lines
        if line.startswith(("ATOM", "HETATM")):
            # Keep only first 66 characters (standard PDB)
            pdb_line = line[:66] if len(line) >= 66 else line

            # Add element symbol at columns 77-78 if we can extract it
            if len(line) > 77:
                element = line[77:79].strip()
                if element:
                    pdb_line = pdb_line.ljust(76) + f"  {element:>2s}"

            pdb_lines.append(pdb_line)
        elif line.startswith(("TER", "END", "MODEL", "ENDMDL", "REMARK")):
            pdb_lines.append(line)

    return "\n".join(pdb_lines)
