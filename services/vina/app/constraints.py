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

"""Pharmacophore constraints, applied to pose selection rather than to search.

Vina ranks by its scoring function, and on some pockets the scoring function
is the part that fails. Measured on the BET bromodomains in November 2026:
docking four domain-selective probes back into their own crystal structures
returned a near-native pose for every one of them, at rank 9, 10 and 17. The
sampling was right and the ranking was wrong -- the top-scored pose was 8 to
10 A from the crystal position while a 0.8 A pose sat further down the list.

That is why this is a selection rule and not a bias inside the search. There
is nothing wrong with the search to fix, and a biased search would be a much
larger change for a problem that a filter over the returned poses solves. It
is also what the bromodomain literature does: published redocking studies
constrain to a heavy-atom contact with the conserved asparagine, or dock
through a pharmacophore whose acceptor site mimics the acetyl-lysine
carbonyl, rather than taking Vina's top pose on trust.

The constraint is deliberately crude -- a distance from named receptor atoms
to the ligand's polar atoms. A richer pharmacophore would need the ligand's
chemistry, which the pose PDBQT does not carry reliably, and the crude
version is enough to express the thing that actually matters here: "the
ligand must be hydrogen-bonded to the residue that defines this pocket".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

# AutoDock types are element-first, so a prefix match picks the family:
# "OA" is an acceptor oxygen, "NA" an acceptor nitrogen. Hydrogens ("H", "HD",
# "HS") and hydrated-docking spherical water pseudo-atoms ("W") are never
# counted as ligand heavy-atom contacts.
HYDROGEN_TYPES = ("H", "HD", "HS")
IGNORED_LIGAND_TYPES = ("H", "HD", "HS", "W")

#: Polar ligand atoms, the default partner for a hydrogen-bond constraint.
DEFAULT_LIGAND_ELEMENTS = ("N", "O")


@dataclass(frozen=True)
class Constraint:
    """One required contact between the receptor and any ligand atom."""

    residue_number: int
    atom_names: tuple[str, ...] = ()
    chain: Optional[str] = None
    residue_name: Optional[str] = None
    max_distance: float = 3.5
    ligand_elements: tuple[str, ...] = DEFAULT_LIGAND_ELEMENTS
    label: str = ""

    def describe(self) -> str:
        if self.label:
            return self.label
        atoms = "/".join(self.atom_names) if self.atom_names else "any atom"
        name = self.residue_name or "residue"
        return f"{name}{self.residue_number}:{atoms} within {self.max_distance:g}A"


@dataclass(frozen=True)
class Atom:
    name: str
    residue_name: str
    residue_number: int
    chain: str
    element: str
    x: float
    y: float
    z: float


def parse_atoms(text: str, *, stop_at_begin_res: bool = False) -> list[Atom]:
    """ATOM and HETATM records from PDB or PDBQT, by column.

    By column rather than by whitespace: PDBQT packs the partial charge and
    the AutoDock type onto the end of the line, and a coordinate that runs
    into its neighbour -- which happens on structures with large coordinates
    -- splits wrongly on whitespace and silently yields the wrong atom.
    """
    atoms: list[Atom] = []
    for line in text.splitlines():
        if stop_at_begin_res and line.startswith("BEGIN_RES"):
            break
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            number = int(line[22:26])
        except (ValueError, IndexError):
            continue
        name = line[12:16].strip().upper()
        # The AutoDock type in columns 78-79 when present, the element
        # otherwise; both are element-first so a prefix match works on either.
        element = (line[76:79].strip() or name).upper()
        atoms.append(
            Atom(
                name=name,
                residue_name=line[17:20].strip().upper(),
                residue_number=number,
                chain=line[21:22].strip(),
                element=element,
                x=x,
                y=y,
                z=z,
            )
        )
    return atoms


def _matches(atom: Atom, constraint: Constraint) -> bool:
    if atom.residue_number != constraint.residue_number:
        return False
    if constraint.chain and atom.chain != constraint.chain:
        return False
    if constraint.residue_name and atom.residue_name != constraint.residue_name:
        return False
    if constraint.atom_names and atom.name not in constraint.atom_names:
        return False
    return True


def _is_hydrogen(atom: Atom) -> bool:
    return atom.element in HYDROGEN_TYPES


def _selected(atom: Atom, elements: Sequence[str]) -> bool:
    if atom.element in IGNORED_LIGAND_TYPES:
        return False
    if not elements:
        return True
    return any(atom.element.startswith(e.upper()) for e in elements)


def _distance(a: Atom, b: Atom) -> float:
    return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))


class ConstraintTargetMissing(ValueError):
    """A constraint names a receptor atom that the receptor does not have."""


def measure(
    pose_atoms: Sequence[Atom],
    receptor_atoms: Sequence[Atom],
    constraint: Constraint,
) -> Optional[float]:
    """Closest approach between the constraint's receptor atoms and the pose.

    ``None`` when the pose has no atom of the requested element, which is a
    real answer -- a ligand with no nitrogen cannot make the contact -- and
    not an error.

    Raises when the *receptor* has no such atom, which is not a real answer:
    it means the constraint names a position that is not in this structure,
    and silently passing every pose would be the worst outcome.
    """
    targets = [a for a in receptor_atoms if _matches(a, constraint)]
    if not targets:
        raise ConstraintTargetMissing(
            f"The receptor has no atom matching {constraint.describe()}. "
            "Check the residue number against this structure's own numbering."
        )
    probes = [a for a in pose_atoms if _selected(a, constraint.ligand_elements)]
    if not probes:
        return None
    return min(_distance(t, p) for t in targets for p in probes)


@dataclass
class Evaluation:
    """How one pose fared against every constraint."""

    satisfied: bool
    distances: dict[str, Optional[float]]


def _merge_flex_atoms(
    receptor_atoms: Sequence[Atom], flex_pdbqt: Optional[str]
) -> list[Atom]:
    """Overlay moved flexible side-chain coordinates onto the rigid receptor atoms."""
    if not flex_pdbqt or not flex_pdbqt.strip():
        return list(receptor_atoms)
    moved = parse_atoms(flex_pdbqt)
    if not moved:
        return list(receptor_atoms)
    by_key = {(a.chain, a.residue_number, a.name): a for a in moved}
    merged: list[Atom] = []
    seen: set[tuple[str, int, str]] = set()
    for atom in receptor_atoms:
        key = (atom.chain, atom.residue_number, atom.name)
        if key in by_key:
            merged.append(by_key[key])
            seen.add(key)
        else:
            merged.append(atom)
    for key, atom in by_key.items():
        if key not in seen:
            merged.append(atom)
    return merged


def evaluate(
    pose_pdbqt: str,
    receptor_atoms: Sequence[Atom],
    constraints: Iterable[Constraint],
    *,
    flex_pdbqt: Optional[str] = None,
) -> Evaluation:
    pose_atoms = parse_atoms(pose_pdbqt, stop_at_begin_res=True)
    effective_receptor = _merge_flex_atoms(receptor_atoms, flex_pdbqt)
    distances: dict[str, Optional[float]] = {}
    satisfied = True
    for constraint in constraints:
        found = measure(pose_atoms, effective_receptor, constraint)
        distances[constraint.describe()] = (
            None if found is None else round(found, 2)
        )
        if found is None or found > constraint.max_distance:
            satisfied = False
    return Evaluation(satisfied=satisfied, distances=distances)


def apply(
    poses: list,
    receptor_text: str,
    constraints: Sequence[Constraint],
    mode: str = "rank",
) -> list:
    """Annotate poses against the constraints, and optionally reorder them.

    Mutates and returns the same pose objects -- they are the response models
    and rebuilding them here would lose whichever fields this module does not
    know about.

    ``rank`` is a stable partition rather than a sort: satisfying poses keep
    their affinity order among themselves and so do the rest, so the only
    thing that changes is which group comes first. Nothing is discarded. A
    run where no pose makes the contact is a result worth returning, and an
    empty list would be indistinguishable from a docking failure.
    """
    if not constraints or not poses:
        return poses

    receptor_atoms = parse_atoms(receptor_text)
    for pose in poses:
        result = evaluate(
            pose.pdbqt,
            receptor_atoms,
            constraints,
            flex_pdbqt=getattr(pose, "flex_pdbqt", None),
        )
        pose.satisfies_constraints = result.satisfied
        pose.constraint_distances = result.distances

    if mode == "rank":
        poses = [p for p in poses if p.satisfies_constraints] + [
            p for p in poses if not p.satisfies_constraints
        ]
    for index, pose in enumerate(poses, start=1):
        pose.rank = index
    return poses
