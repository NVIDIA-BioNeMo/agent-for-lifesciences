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

"""Putting a candidate pose in the reference's frame, and saying how far it missed.

A fingerprint comparison says *which* contacts a candidate failed to reproduce.
It cannot say whether the candidate came close, and that is usually the actionable
part: a group two angstroms short of a reference contact needs a longer linker,
while one pointing into a different subpocket needs a different scaffold. Those
are opposite edits and the fingerprint alone does not distinguish them.

The obstruction is that two co-folds do not share a frame. Boltz places the
complex wherever it likes, so comparing a candidate's coordinates against the
reference's is meaningless until the receptors are superposed. Superposing on the
*pocket* rather than on the whole chain is deliberate: a flexible loop 40 A away
contributes to a global fit without being relevant, and the binding site is what
has to coincide for a displacement to mean anything.

What comes out is one PDB the viewer can show directly -- reference receptor,
reference ligand and candidate ligand on separate chains -- plus a displacement
per reference contact. Those two together are the thing the fingerprint cannot
be: a picture of where the candidate actually went, and a number saying how far
that is from where it needed to be.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .interactions import PIPELINE_LIGAND_NAMES, biolip_artifacts

logger = logging.getLogger(__name__)

# Residues with a CA within this distance of any ligand atom form the pocket the
# superposition is fitted on. Roughly two solvation shells: wide enough that a
# ligand reaching into a side channel still has receptor on both sides of it,
# narrow enough to exclude a domain that moves independently.
POCKET_RADIUS_A = 10.0

# Below this many matched CA pairs a superposition is not determined by the
# pocket -- three points fix a rigid body exactly, which means zero residual and
# no evidence the fit is right. Ten leaves enough redundancy for the RMSD to
# mean something.
MIN_POCKET_RESIDUES = 10

# Above this the receptors did not really superpose, and every displacement
# measured in the fitted frame inherits the error. Two co-folds of one target
# normally land well under 1 A over the pocket.
SUSPECT_RMSD_A = 2.0

# Chains the overlay writes the two ligands onto. The receptor keeps its own
# chain IDs; these two are reassigned so the viewer can colour them apart, and
# so a downstream PLIP run can be pointed at either one by chain.
REFERENCE_LIGAND_CHAIN = "R"
CANDIDATE_LIGAND_CHAIN = "L"

# How close a candidate atom has to be to a reference contact point before the
# contact is plausibly reproduced.
#
# These are calibrated against the floor, not chosen from PLIP's cutoffs. A
# contact point is the centroid of every interaction sharing one coarse key, and
# when a residue is engaged from two atoms that centroid is a place no atom
# occupies -- so even a molecule aligned against *itself* does not score zero.
# Measured over all 422 contacts in the 52 SMDD-Bench type-3 references, a
# self-alignment gives a median of 0.00 A but a 90th percentile of 1.17, a 99th
# of 2.08 and a maximum of 2.63. A 1.5 A bar would therefore call 5% of
# *perfect* reproductions a miss, which is the one error this must not make.
#
# So: 2.0 A admits 99% of perfect reproductions, and 3.5 A admits all of them
# with room for a genuine near-miss. Neither is a verdict on whether the contact
# forms -- only a PLIP run on the candidate answers that. They sort the
# displacement list into "this is already where it needs to be", "this is close
# enough that a linker length fixes it", and "this is in the wrong subpocket".
CLOSE_ENOUGH_A = 2.0
WITHIN_REACH_A = 3.5


class AlignmentError(Exception):
    """Raised when two structures cannot be put in a common frame."""


@dataclass
class Atom:
    """One ATOM or HETATM record, kept as the fields alignment needs."""

    record: str
    serial: int
    name: str
    alt_loc: str
    residue_name: str
    chain: str
    residue_number: int
    insertion: str
    x: float
    y: float
    z: float
    occupancy: str
    temperature: str
    element: str
    line: str

    @property
    def point(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    @property
    def residue_key(self) -> tuple[str, int, str]:
        return (self.chain, self.residue_number, self.insertion)

    def moved(self, point: np.ndarray) -> "Atom":
        """A copy at a new position, with the source line left behind.

        The line is dropped rather than patched because it no longer describes
        the atom; `to_pdb_line` rebuilds it from the fields.
        """
        return Atom(
            **{
                **self.__dict__,
                "x": float(point[0]),
                "y": float(point[1]),
                "z": float(point[2]),
                "line": "",
            }
        )

    def to_pdb_line(self, serial: int, chain: str = "") -> str:
        """Render as a fixed-column PDB record.

        Written out by column rather than with an f-string template because the
        columns are the format: an atom name is left-justified from column 14
        for four-character names and right-justified in column 14 otherwise,
        and getting that wrong is how a carbon silently becomes a calcium.
        """
        name = self.name
        if len(name) < 4 and len(self.element.strip()) < 2:
            name = f" {name:<3}"
        else:
            name = f"{name:<4}"
        return (
            f"{self.record:<6}"
            f"{serial:>5} "
            f"{name}"
            f"{self.alt_loc:1}"
            f"{self.residue_name:>3} "
            f"{(chain or self.chain):1}"
            f"{self.residue_number:>4}"
            f"{self.insertion:1}   "
            f"{self.x:>8.3f}{self.y:>8.3f}{self.z:>8.3f}"
            f"{self.occupancy:>6}{self.temperature:>6}"
            f"          "
            f"{self.element:>2}"
        )


def parse_pdb(text: str) -> list[Atom]:
    """Read ATOM and HETATM records, skipping altlocs other than the first.

    Alternate conformations are skipped rather than averaged: a residue modelled
    in two positions has two real positions, and the mean of them is a place no
    atom occupies.
    """
    atoms: list[Atom] = []
    for line in text.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if len(line) < 54:
            continue
        alt_loc = line[16]
        if alt_loc not in (" ", "A"):
            continue
        try:
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            residue_number = int(line[22:26])
        except ValueError:
            continue
        try:
            serial = int(line[6:11])
        except ValueError:
            serial = len(atoms) + 1
        element = line[76:78].strip() if len(line) >= 78 else ""
        if not element:
            # Deriving it from the atom name is the old convention and is what
            # most minimal writers rely on.
            element = line[12:16].strip()[:1]
        atoms.append(
            Atom(
                record=line[:6].strip().ljust(6)[:6].strip(),
                serial=serial,
                name=line[12:16].strip(),
                alt_loc=" ",
                residue_name=line[17:20].strip(),
                chain=line[21],
                residue_number=residue_number,
                insertion=line[26],
                x=x,
                y=y,
                z=z,
                occupancy=(line[54:60].strip() or "1.00"),
                temperature=(line[60:66].strip() or "0.00"),
                element=element.upper(),
                line=line,
            )
        )
    return atoms


def _ligand_atoms(atoms: list[Atom], designation: str = "") -> list[Atom]:
    """The atoms of the ligand of interest.

    ``designation`` may be a residue name, a chain ID, or ``NAME:CHAIN:NUMBER``
    as PLIP writes it. With nothing given, the largest HETATM group that is not
    water and not a crystallisation additive wins -- the same judgment
    ``interactions`` makes, for the same reason: a glycan has more atoms than
    many drugs and is almost never the point of the calculation.
    """
    hetatms = [
        atom
        for atom in atoms
        if atom.record == "HETATM" and atom.residue_name not in ("HOH", "WAT", "DOD")
    ]
    if not hetatms:
        return []

    groups: dict[tuple[str, int, str], list[Atom]] = {}
    for atom in hetatms:
        groups.setdefault(
            (atom.chain, atom.residue_number, atom.residue_name), []
        ).append(atom)

    if designation:
        wanted = designation.strip().upper()
        parts = wanted.split(":")
        for key, group in groups.items():
            chain, number, name = key
            if wanted in (name, chain) or (
                len(parts) == 3 and [name, chain, str(number)] == parts
            ):
                return group
        raise AlignmentError(
            f"No ligand matching '{designation}'. Present: "
            + ", ".join(sorted({f"{k[2]}:{k[0]}:{k[1]}" for k in groups}))
        )

    artifacts = biolip_artifacts()
    preferred = {
        key: group
        for key, group in groups.items()
        if key[2] in PIPELINE_LIGAND_NAMES or key[2] not in artifacts
    }
    return max((preferred or groups).values(), key=len)


def _pocket_residues(
    atoms: list[Atom], ligand: list[Atom], radius: float
) -> dict[tuple[str, int, str], Atom]:
    """CA atoms whose residue comes within ``radius`` of the ligand.

    Keyed by residue so two structures can be matched on numbering. Co-folds of
    one target share it by construction; a crystal structure and a prediction
    may not, which is what the matched-residue count is there to expose.
    """
    if not ligand:
        return {}
    ligand_points = np.array([atom.point for atom in ligand])
    pocket: dict[tuple[str, int, str], Atom] = {}
    for atom in atoms:
        if atom.record != "ATOM" or atom.name != "CA":
            continue
        distances = np.linalg.norm(ligand_points - np.array(atom.point), axis=1)
        if distances.min() <= radius:
            pocket[atom.residue_key] = atom
    return pocket


def kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation carrying ``mobile`` onto ``target``.

    The textbook construction, with the one correction that matters: when the
    covariance matrix is near-degenerate the SVD can return a reflection, which
    superposes the points beautifully and inverts the structure's chirality. The
    determinant check flips the least-significant axis back.

    Returns ``(rotation, translation)`` for ``point @ rotation.T + translation``.
    """
    mobile_centre = mobile.mean(axis=0)
    target_centre = target.mean(axis=0)
    covariance = (mobile - mobile_centre).T @ (target - target_centre)
    u, _singular, vt = np.linalg.svd(covariance)
    if np.linalg.det(vt.T @ u.T) < 0:
        vt = vt.copy()
        vt[-1] *= -1
    rotation = vt.T @ u.T
    return rotation, target_centre - rotation @ mobile_centre


@dataclass
class Displacement:
    """How far a candidate atom is from where the reference made a contact."""

    key: str
    reference_point: list[float]
    distance: Optional[float]
    nearest_atom: str = ""
    nearest_element: str = ""

    @property
    def verdict(self) -> str:
        """Which of the three edits this displacement calls for.

        Not a prediction that the contact forms. Only PLIP on the candidate
        answers that; this says whether the candidate is in the right place to
        have a chance.
        """
        if self.distance is None:
            return "no candidate atom"
        if self.distance <= CLOSE_ENOUGH_A:
            return "reached"
        if self.distance <= WITHIN_REACH_A:
            return "near"
        return "far"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "reference_point": self.reference_point,
            "distance": self.distance,
            "nearest_atom": self.nearest_atom,
            "nearest_element": self.nearest_element,
            "verdict": self.verdict,
        }


@dataclass
class Alignment:
    """One superposition and everything measured in its frame."""

    rmsd: float
    matched_residues: int
    overlay_pdb: str
    centroid_shift: float
    reference_ligand: str
    candidate_ligand: str
    displacements: list[Displacement] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        reached = [d for d in self.displacements if d.verdict == "reached"]
        near = [d for d in self.displacements if d.verdict == "near"]
        return {
            "rmsd": self.rmsd,
            "matched_residues": self.matched_residues,
            "overlay_pdb": self.overlay_pdb,
            "centroid_shift": self.centroid_shift,
            "reference_ligand": self.reference_ligand,
            "candidate_ligand": self.candidate_ligand,
            "reference_ligand_chain": REFERENCE_LIGAND_CHAIN,
            "candidate_ligand_chain": CANDIDATE_LIGAND_CHAIN,
            "displacements": [d.to_dict() for d in self.displacements],
            "num_reached": len(reached),
            "num_near": len(near),
            "num_far": len(self.displacements) - len(reached) - len(near),
            "warnings": self.warnings,
        }


def _overlay(
    receptor: list[Atom], reference_ligand: list[Atom], candidate_ligand: list[Atom]
) -> str:
    """One PDB holding the reference frame and both ligands.

    The ligands go on reserved chains so the viewer can colour them apart and a
    downstream PLIP run can be pointed at either. Serials are renumbered because
    two structures each numbering from 1 would otherwise collide, and some
    readers key connectivity off the serial.
    """
    lines: list[str] = []
    serial = 1
    for atom in receptor:
        lines.append(atom.to_pdb_line(serial))
        serial += 1
    lines.append("TER")
    for atom in reference_ligand:
        lines.append(atom.to_pdb_line(serial, REFERENCE_LIGAND_CHAIN))
        serial += 1
    lines.append("TER")
    for atom in candidate_ligand:
        lines.append(atom.to_pdb_line(serial, CANDIDATE_LIGAND_CHAIN))
        serial += 1
    lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _displacements(
    contact_points: dict[str, list[float]], ligand: list[Atom]
) -> list[Displacement]:
    """Distance from each reference contact point to the nearest candidate atom.

    Nearest *any* atom, not nearest atom of a matching type. Saying "your closest
    atom to this H-bond site is a carbon 1.1 A away" is more useful than saying
    no donor was found: it names both the position being reached and the thing
    that has to change about it.
    """
    if not contact_points:
        return []
    if not ligand:
        return [
            Displacement(key=key, reference_point=list(point), distance=None)
            for key, point in sorted(contact_points.items())
        ]

    points = np.array([atom.point for atom in ligand])
    out: list[Displacement] = []
    for key, point in sorted(contact_points.items()):
        if not point or len(point) != 3:
            continue
        distances = np.linalg.norm(points - np.array(point, dtype=float), axis=1)
        index = int(distances.argmin())
        out.append(
            Displacement(
                key=key,
                reference_point=[round(float(value), 3) for value in point],
                distance=round(float(distances[index]), 2),
                nearest_atom=ligand[index].name,
                nearest_element=ligand[index].element,
            )
        )
    return out


def align(
    reference_pdb: str,
    candidate_pdb: str,
    reference_ligand: str = "",
    candidate_ligand: str = "",
    contact_points: Optional[dict[str, list[float]]] = None,
    pocket_radius: float = POCKET_RADIUS_A,
) -> Alignment:
    """Superpose a candidate complex on a reference one over the shared pocket.

    Args:
        reference_pdb: The complex whose frame everything is reported in.
        candidate_pdb: The complex to move.
        reference_ligand: Residue name, chain, or ``NAME:CHAIN:NUMBER``. Auto if
            empty.
        candidate_ligand: Same, for the candidate.
        contact_points: Reference contact coordinates keyed as a class
            fingerprint is, from ``LigandSite.contact_points`` or the consensus
            fold. Must be in the reference's frame, which is where the whole
            construction puts them.
        pocket_radius: Distance from the reference ligand within which a residue
            counts as pocket.

    Returns:
        The alignment, with the overlay PDB and a displacement per contact.

    Raises:
        AlignmentError: If either structure has no ligand, or the two share too
            few pocket residues to determine a superposition.
    """
    reference_atoms = parse_pdb(reference_pdb)
    candidate_atoms = parse_pdb(candidate_pdb)
    if not reference_atoms:
        raise AlignmentError("The reference structure has no atom records.")
    if not candidate_atoms:
        raise AlignmentError("The candidate structure has no atom records.")

    reference_group = _ligand_atoms(reference_atoms, reference_ligand)
    candidate_group = _ligand_atoms(candidate_atoms, candidate_ligand)
    if not reference_group:
        raise AlignmentError("The reference structure has no ligand to align on.")
    if not candidate_group:
        raise AlignmentError("The candidate structure has no ligand to align.")

    reference_pocket = _pocket_residues(
        reference_atoms, reference_group, pocket_radius
    )
    candidate_pocket = _pocket_residues(
        candidate_atoms, candidate_group, pocket_radius
    )
    shared = sorted(set(reference_pocket) & set(candidate_pocket))

    warnings: list[str] = []
    if len(shared) < MIN_POCKET_RESIDUES:
        raise AlignmentError(
            f"Only {len(shared)} pocket residue(s) are shared between the two "
            f"structures ({len(reference_pocket)} in the reference, "
            f"{len(candidate_pocket)} in the candidate), which is too few to "
            f"determine a superposition. The usual cause is different residue "
            f"numbering; align structures of the same target, numbered alike."
        )

    mobile = np.array([candidate_pocket[key].point for key in shared])
    target = np.array([reference_pocket[key].point for key in shared])
    rotation, translation = kabsch(mobile, target)

    fitted = mobile @ rotation.T + translation
    rmsd = float(np.sqrt(((fitted - target) ** 2).sum(axis=1).mean()))
    if rmsd > SUSPECT_RMSD_A:
        warnings.append(
            f"The pocket superposed to only {rmsd:.2f} A RMSD over "
            f"{len(shared)} residues. Every displacement below is measured in "
            f"this frame and carries that error, so treat differences smaller "
            f"than it as noise."
        )

    moved_candidate = [
        atom.moved(np.array(atom.point) @ rotation.T + translation)
        for atom in candidate_group
    ]
    receptor = [atom for atom in reference_atoms if atom.record == "ATOM"]

    reference_centroid = np.array([a.point for a in reference_group]).mean(axis=0)
    candidate_centroid = np.array([a.point for a in moved_candidate]).mean(axis=0)
    centroid_shift = float(np.linalg.norm(candidate_centroid - reference_centroid))

    displacements = _displacements(contact_points or {}, moved_candidate)

    return Alignment(
        rmsd=round(rmsd, 3),
        matched_residues=len(shared),
        overlay_pdb=_overlay(receptor, reference_group, moved_candidate),
        centroid_shift=round(centroid_shift, 2),
        reference_ligand=(
            f"{reference_group[0].residue_name}:{reference_group[0].chain}:"
            f"{reference_group[0].residue_number}"
        ),
        candidate_ligand=(
            f"{candidate_group[0].residue_name}:{candidate_group[0].chain}:"
            f"{candidate_group[0].residue_number}"
        ),
        displacements=displacements,
        warnings=warnings,
    )
