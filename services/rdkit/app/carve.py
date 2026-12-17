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

"""Cutting a posed ligand into fragments that keep their coordinates.

Scaffold hopping asks for a molecule that makes the same contacts from a
different scaffold. The contacts are positions in space, and the reference's
pose is given -- so the operation that answers the question is to hold the
groups that make the contacts where they sit and build a new scaffold between
them. :mod:`fragment_link` already does the building; what it needs is posed
fragments, and Fragment Assembly is simply handed those while Scaffold Hopping
is handed one whole posed ligand instead.

This module is that missing step. It cuts the ligand on its own bond graph and
carries every piece's coordinates out with it, which is the part a SMILES edit
cannot do: a fragment written as text has no position, and a scaffold hop typed
as text is a 3D placement problem solved blind. Measured on one benchmark run,
an agent doing exactly that transposed a glycosidic bond -- same atom count,
heteroatom moved from one junction to the other -- across every candidate it
built, and never saw it, because an anomeric centre is not salient in a SMILES
template.

Three decisions, each of which could have gone another way:

**Cut on BRICS, fall back to RECAP, then to single acyclic bonds.** BRICS cuts
where medicinal chemists disconnect, so the pieces come out as intact functional
groups -- a urea, a diol, an aryl -- rather than arbitrary atom sets. That
matters because the pieces are what gets kept verbatim, and a half-amide is not
a group anyone can keep. A molecule with no BRICS bond is not a failure, it is a
molecule whose chemistry RECAP describes better, and a ring assembly with
neither still has rotatable single bonds to cut.

**Report which contacts each piece makes, never decide.** A piece earns its
place by making a contact, and which contacts matter is the caller's judgment --
the grader's consensus fingerprint, the task's prose, or a chemist's. So every
piece comes back with the contacts attributed to it, and the caller picks.

Attribution takes a contact two ways, because the caller usually holds only the
cheap one. Given a ligand point -- the coordinate PLIP reports for the
interacting atom -- the piece holding the nearest atom owns it. Given only a key
like ``A:188:hbond``, the residue is looked up in the complex that was handed in
anyway and the piece with an atom nearest *that residue* owns it. The second is
coarser and needs nothing passed around, which matters because a caller copying
coordinate triples by hand is a caller introducing errors.

**Hydrogens, not dummy atoms, at the cut.** :mod:`fragment_link` opens its own
attachment points by finding heavy atoms that carry a hydrogen, because that is
what SMDD-Bench's own fragment SDFs look like -- valence-complete, no dummies.
Capping with ``[*]`` would hand it a molecule it has to clean up first and would
change the heavy-atom count every gate measures.

Two things are easy to get wrong here and both were, first time:

**A cut atom needs its hydrogen count reset before anything can kekulize it.**
Break the glycosidic bond off adenine and N9 becomes a pyrrole-type nitrogen
that is still flagged aromatic and now has no substituent and no hydrogen.
Sanitization fails with "Can't kekulize", the fallback drops aromaticity, and
the piece comes back as ``NC1NCNC2NCNC12`` -- a real-looking molecule that is
not adenine. So every atom on a broken bond gets its implicit-hydrogen state
cleared and its explicit count raised by the bonds it lost.

**BRICS shreds the groups most worth keeping.** Its L1/L5 environments cut the
amide C-N bond itself, so a urea leaves ``N``, ``C=O`` and ``N`` as three
one-atom pieces and the group that made the hydrogen bonds is gone. Rather than
enumerate protected SMARTS, any piece below the size worth pinning is absorbed
into the neighbour it is bonded to, largest first, until nothing small is left.
That reassembles ureas, amides, esters and sulfonamides without naming any of
them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, BRICS, Recap

logger = logging.getLogger(__name__)

# A contact is attributed to the piece holding the atom nearest its ligand
# point, and only when that atom is close enough to be the one PLIP meant.
# PLIP reports the interacting atom's own coordinate for most families and a
# ring centroid for pi-stacking, so the tolerance has to cover a ring radius.
CONTACT_TOLERANCE_A = 2.0

# How far a ligand atom may sit from a residue and still be called the atom that
# contacts it, when the contact arrived as a key with no coordinate. PLIP's own
# hydrophobic cutoff is 4.0 A and its hydrogen bonds reach 4.1 A donor-acceptor,
# so anything inside this is a contact by somebody's definition and anything
# outside is a different part of the molecule.
RESIDUE_CONTACT_REACH_A = 4.5

# Pieces smaller than this are linker remnants rather than groups worth keeping:
# a lone methylene carries no pharmacophore and pinning it only constrains the
# bridge that should be free to change.
MIN_FRAGMENT_HEAVY_ATOMS = 3

# Above this, a "fragment" is most of the molecule and keeping it is not a
# scaffold hop. Reported rather than dropped, because the caller may be carving
# a large ligand where two thirds is still a legitimate retained core.
LARGE_FRAGMENT_FRACTION = 0.75


class CarveError(Exception):
    """A ligand that could not be read or cut at all."""


@dataclass
class Piece:
    """One fragment of the ligand, with its coordinates and what it touches."""

    index: int
    smiles: str
    heavy_atoms: int
    atom_indices: list[int]
    centroid: list[float]
    contacts: list[str] = field(default_factory=list)
    sdf: str = ""
    cut_bonds: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "smiles": self.smiles,
            "heavy_atoms": self.heavy_atoms,
            "atom_indices": self.atom_indices,
            "centroid": [round(float(c), 3) for c in self.centroid],
            "contacts": self.contacts,
            "num_contacts": len(self.contacts),
            "cut_bonds": self.cut_bonds,
            "sdf": self.sdf,
        }


_WATER_RESNAMES = frozenset({"HOH", "WAT", "DOD", "H2O", "TIP", "TIP3", "SOL"})


def _ligand_from_complex(
    complex_pdb: str,
    ligand_chain: str,
    template_mol: Optional[Chem.Mol] = None,
) -> tuple[Chem.Mol, list[str], str]:
    """Pull the ligand off one chain of a complex, keeping its coordinates.

    When a chain holds both polymer ``ATOM`` residues (e.g. a peptide co-factor)
    and a small-molecule ``HETATM`` ligand, isolates the non-water ``HETATM``
    residue (matching ``template_mol`` heavy-atom count when multiple HETATM
    residues exist) and returns an explicit warning so the caller knows polymer
    atoms on the same chain were excluded.
    """
    chain_warnings: list[str] = []
    atom_lines: list[str] = []
    het_by_res: dict[tuple[str, str], list[str]] = {}

    for line in complex_pdb.splitlines():
        if len(line) <= 21 or line[21] != ligand_chain:
            continue
        if line.startswith("HETATM"):
            resname = line[17:20].strip().upper()
            if resname in _WATER_RESNAMES:
                continue
            resseq = line[22:26].strip()
            het_by_res.setdefault((resname, resseq), []).append(line)
        elif line.startswith("ATOM"):
            atom_lines.append(line)

    if not het_by_res and not atom_lines:
        raise CarveError(
            f"No atoms on chain '{ligand_chain}'. Name the chain the ligand sits "
            f"on; a co-folded complex usually puts it on 'L'."
        )

    ligand_id = f"chain:{ligand_chain}"
    if het_by_res:
        if atom_lines:
            chain_warnings.append(
                f"Chain '{ligand_chain}' contains both polymer ATOM records "
                f"({len(atom_lines)} atoms) and HETATM ligand(s); isolated HETATM "
                "ligand only and excluded the polymer chain."
            )
        if len(het_by_res) == 1:
            (rn, rs), lines = next(iter(het_by_res.items()))
            ligand_id = f"{rn}:{ligand_chain}:{rs}"
        else:
            target_heavy = (
                template_mol.GetNumHeavyAtoms() if template_mol is not None else None
            )

            def _heavy_count(res_lines: list[str]) -> int:
                return sum(
                    1
                    for ln in res_lines
                    if (ln[76:78].strip() or ln[12:16].strip()[:1]).upper()
                    not in ("H", "D")
                )

            if target_heavy is not None:
                best_key = min(
                    het_by_res,
                    key=lambda k: abs(_heavy_count(het_by_res[k]) - target_heavy),
                )
            else:
                best_key = max(het_by_res, key=lambda k: _heavy_count(het_by_res[k]))
            rn, rs = best_key
            lines = het_by_res[best_key]
            ligand_id = f"{rn}:{ligand_chain}:{rs}"
            chain_warnings.append(
                f"Multiple HETATM residues found on chain '{ligand_chain}'; "
                f"selected {ligand_id}."
            )
    else:
        lines = atom_lines

    block = "\n".join(lines) + "\nEND\n"
    mol = Chem.MolFromPDBBlock(block, sanitize=False, removeHs=False)
    if mol is None:
        raise CarveError(f"RDKit could not read the atoms on chain '{ligand_chain}'.")
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        # Geometry is what this module needs; a valence complaint from a
        # predicted ligand must not stop the carve.
        logger.warning("Ligand on chain %s did not sanitize; carving anyway", ligand_chain)

    # Hydrogens are dropped here and re-added per piece. A co-folded ligand
    # carries none anyway, and where one does -- a crystal structure, a
    # minimised pose -- keeping them stops the bond-order template from
    # matching, which silently costs every aromatic ring in the carve.
    # `removeHs` on the reader cannot do this: it is ignored when sanitization
    # is off, which is why the ligand has to be sanitized first.
    try:
        mol = Chem.RemoveHs(mol)
    except Exception:
        logger.warning("Could not remove hydrogens from the ligand; carving as read")
    return mol, chain_warnings, ligand_id


def _read_template(text: str) -> Optional[Chem.Mol]:
    """A template from either a SMILES or an SDF molblock.

    Callers hold whichever the task gave them -- ``reference.sdf`` as often as a
    SMILES string -- and making them convert first is a step that can go wrong
    for no reason.
    """
    if not text.strip():
        return None
    # A molblock is positional: its first three lines are title, program and
    # comment, and any of them may be blank. Stripping leading whitespace
    # shifts the counts line up and the parse returns None, which then looks
    # like "the template did not match" rather than "the template was mangled".
    if "V2000" in text or "V3000" in text or "$$$$" in text:
        mol = Chem.MolFromMolBlock(text)
        if mol is not None:
            return mol
        logger.warning("Template looked like a molblock but did not parse")
    return Chem.MolFromSmiles(text.strip().splitlines()[0].split()[0])


def _template_matched(mol: Chem.Mol, template_text: str) -> Chem.Mol:
    """Restore bond orders from a template, when one is available.

    A PDB block carries no bond orders, so an aromatic ring read from one comes
    back as alternating singles and the BRICS patterns that look for aromatic
    bonds never fire. The task's own ``reference.sdf`` or SMILES is the template
    for exactly this.
    """
    template = _read_template(template_text)
    if template is None:
        logger.warning("Template did not parse; carving the PDB perception")
        return mol
    try:
        return AllChem.AssignBondOrdersFromTemplate(template, mol)
    except Exception:
        logger.warning("Template did not match the ligand; carving the PDB perception")
        return mol


def _cut_bonds(mol: Chem.Mol) -> tuple[list[int], str]:
    """Bond indices to break, and which scheme found them."""
    brics = [
        mol.GetBondBetweenAtoms(a, b).GetIdx()
        for (a, b), _ in BRICS.FindBRICSBonds(mol)
        if mol.GetBondBetweenAtoms(a, b) is not None
    ]
    if brics:
        return sorted(set(brics)), "brics"

    try:
        hierarchy = Recap.RecapDecompose(mol)
        recap: list[int] = []
        for child in hierarchy.GetLeaves().values():
            match = mol.GetSubstructMatch(child.mol)
            if not match:
                continue
            inside = set(match)
            for bond in mol.GetBonds():
                if (bond.GetBeginAtomIdx() in inside) != (bond.GetEndAtomIdx() in inside):
                    recap.append(bond.GetIdx())
        if recap:
            return sorted(set(recap)), "recap"
    except Exception:
        logger.warning("RECAP decomposition failed; falling back to acyclic single bonds")

    # Last resort: every rotatable-looking acyclic single bond between two heavy
    # atoms that each have other heavy neighbours. Cutting a terminal methyl off
    # yields nothing worth pinning.
    acyclic = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
        if begin.GetAtomicNum() == 1 or end.GetAtomicNum() == 1:
            continue
        if _heavy_degree(begin) < 2 or _heavy_degree(end) < 2:
            continue
        acyclic.append(bond.GetIdx())
    return sorted(set(acyclic)), "acyclic"


def _heavy_degree(atom: Chem.Atom) -> int:
    return sum(1 for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() > 1)


def _piece_sdf(
    mol: Chem.Mol, atom_indices: set[int], lost_bonds: dict[int, int], name: str
) -> tuple[str, str, int]:
    """One piece as a posed SDF, plus its SMILES and heavy-atom count.

    Built by deleting every other atom from a copy, so the surviving atoms keep
    the conformer coordinates they had in the complex.

    ``lost_bonds`` maps each atom index to how many bonds the cut took from it.
    Those atoms get their implicit-hydrogen state cleared and their explicit
    count raised to match, which is what lets the piece kekulize: an aromatic
    nitrogen that has lost its only substituent is otherwise a ring RDKit
    refuses to resolve, and the fallback sanitization silently returns a
    different molecule.
    """
    editable = Chem.RWMol(mol)
    for index, broken in lost_bonds.items():
        if index not in atom_indices or broken <= 0:
            continue
        atom = editable.GetAtomWithIdx(index)
        atom.SetNoImplicit(False)
        atom.SetNumExplicitHs(atom.GetNumExplicitHs() + broken)

    for index in sorted(set(range(mol.GetNumAtoms())) - atom_indices, reverse=True):
        editable.RemoveAtom(index)
    piece = editable.GetMol()

    Chem.SanitizeMol(piece)
    # addCoords so the new hydrogens land somewhere physical rather than at the
    # origin, which would make the piece unusable as a pose.
    piece = Chem.AddHs(piece, addCoords=True)
    piece.SetProp("_Name", name)

    heavy = sum(1 for atom in piece.GetAtoms() if atom.GetAtomicNum() > 1)
    smiles = Chem.MolToSmiles(Chem.RemoveHs(piece))
    return Chem.MolToMolBlock(piece), smiles, heavy


def _absorb_small_groups(
    mol: Chem.Mol,
    groups: list[set[int]],
    bonds: list[int],
    min_heavy_atoms: int,
) -> list[set[int]]:
    """Merge every piece too small to pin into the neighbour it hangs off.

    BRICS cuts the amide bond itself, so a urea arrives as three one-atom
    pieces and the group that made the hydrogen bonds has ceased to exist.
    Absorbing by size rather than by a list of protected groups keeps ureas,
    amides, esters, sulfonamides and anything else BRICS splits, without this
    module having to know their names.

    Largest neighbour first, repeated until nothing small remains, so a chain of
    remnants collapses toward the substantial piece at its end rather than
    pairing up with each other.
    """

    def heavy(group: set[int]) -> int:
        return sum(1 for i in group if mol.GetAtomWithIdx(i).GetAtomicNum() > 1)

    working = [set(group) for group in groups]
    for _ in range(len(working)):
        small = [i for i, g in enumerate(working) if g and heavy(g) < min_heavy_atoms]
        if not small:
            break
        # Smallest first: a one-atom remnant should pick its home before a
        # two-atom one tries to adopt it.
        small.sort(key=lambda i: heavy(working[i]))
        merged = False
        for index in small:
            group = working[index]
            neighbours: set[int] = set()
            for bond_idx in bonds:
                bond = mol.GetBondWithIdx(bond_idx)
                ends = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
                if ends[0] in group or ends[1] in group:
                    other = ends[1] if ends[0] in group else ends[0]
                    for candidate, g in enumerate(working):
                        if candidate != index and other in g:
                            neighbours.add(candidate)
            if not neighbours:
                continue
            target = max(neighbours, key=lambda i: heavy(working[i]))
            working[target] |= group
            working[index] = set()
            merged = True
            break
        if not merged:
            break

    return [g for g in working if g]


def _residue_atoms(complex_pdb: str, ligand_chain: str) -> dict[tuple[str, int], np.ndarray]:
    """Coordinates of every protein residue, keyed by ``(chain, number)``.

    Used to place a contact given only its key. The complex is already in hand,
    so resolving ``A:188:hbond`` to a position costs a parse rather than asking
    the caller to carry coordinates around.
    """
    residues: dict[tuple[str, int], list[list[float]]] = {}
    for line in complex_pdb.splitlines():
        if not line.startswith(("ATOM", "HETATM")) or len(line) < 54:
            continue
        chain = line[21]
        if chain == ligand_chain:
            continue
        try:
            number = int(line[22:26])
            point = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError:
            continue
        residues.setdefault((chain, number), []).append(point)
    return {key: np.array(points) for key, points in residues.items()}


def _parse_contact_key(key: str) -> Optional[tuple[str, int]]:
    """``A:188:hbond`` or ``A:188:LEU:hbond`` to ``("A", 188)``."""
    parts = key.split(":")
    if len(parts) < 3:
        return None
    try:
        return parts[0], int(parts[1])
    except ValueError:
        return None


def _attribute_contacts(
    mol: Chem.Mol,
    pieces: list[Piece],
    contacts: list[dict[str, Any]],
    residues: dict[tuple[str, int], np.ndarray],
) -> list[str]:
    """Assign each contact to a piece, by ligand point or by residue.

    Returns the keys that could be placed on no piece, which is a finding rather
    than a detail: a contact made by an atom the carve did not keep is a contact
    the re-bridged molecule will have to make some other way.
    """
    if not contacts:
        return []
    conformer = mol.GetConformer()
    positions = np.array(
        [list(conformer.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
    )
    owner = {index: piece for piece in pieces for index in piece.atom_indices}
    unattributed: list[str] = []

    for contact in contacts:
        key = contact.get("key") or contact.get("class_key")
        if not key:
            continue
        point = contact.get("ligand_point")

        if point and len(point) == 3:
            distances = np.linalg.norm(positions - np.array(point, dtype=float), axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] > CONTACT_TOLERANCE_A:
                logger.debug(
                    "Contact %s sits %.2f A from the nearest ligand atom", key, distances[nearest]
                )
                unattributed.append(key)
                continue
        else:
            # No coordinate: place the contact by its residue instead. The owner
            # is the piece reaching closest to that residue, which is coarser
            # than the atom PLIP actually named but needs nothing carried over.
            parsed = _parse_contact_key(key)
            residue_points = residues.get(parsed) if parsed else None
            if residue_points is None or not len(residue_points):
                unattributed.append(key)
                continue
            distances = np.array(
                [np.min(np.linalg.norm(residue_points - p, axis=1)) for p in positions]
            )
            nearest = int(np.argmin(distances))
            if distances[nearest] > RESIDUE_CONTACT_REACH_A:
                unattributed.append(key)
                continue

        piece = owner.get(nearest)
        if piece is None:
            unattributed.append(key)
        elif key not in piece.contacts:
            piece.contacts.append(key)
    return unattributed


def carve_posed_ligand(
    complex_pdb: str,
    ligand_chain: str = "L",
    template_smiles: Optional[str] = None,
    contacts: Optional[list[dict[str, Any]]] = None,
    contact_keys: Optional[list[str]] = None,
    min_heavy_atoms: int = MIN_FRAGMENT_HEAVY_ATOMS,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Cut a posed ligand into fragments that keep their coordinates.

    Args:
        complex_pdb: The complex, as PDB text.
        ligand_chain: Chain the ligand sits on.
        template_smiles: Optional SMILES or SDF molblock to restore bond orders
            a PDB block cannot carry. Without it an aromatic ring reads as
            alternating singles and BRICS finds nothing.
        contacts: Optional interaction records carrying ``key`` and optionally
            ``ligand_point``, as ``plip_interactions`` reports them. Placed on
            the piece holding the atom nearest the point.
        contact_keys: Optional bare keys like ``A:188:hbond``, placed on the
            piece reaching closest to that residue in the complex. Coarser than
            a point and needs nothing carried over.
        min_heavy_atoms: Pieces below this are absorbed into a neighbour rather
            than reported.

    Returns:
        ``(report, error)``. The report carries every piece with its posed SDF,
        the ligand's own SMILES, which cutting scheme fired, and the pieces that
        make contacts -- which is the set a caller hands to ``fragment_link``.
    """
    template_mol = _read_template(template_smiles) if template_smiles else None
    try:
        mol, chain_warnings, ligand_id = _ligand_from_complex(
            complex_pdb, ligand_chain, template_mol=template_mol
        )
    except CarveError as exc:
        return None, str(exc)

    if mol.GetNumConformers() == 0:
        return None, "The ligand carries no coordinates, so there is no pose to keep."

    if template_smiles:
        mol = _template_matched(mol, template_smiles)

    bonds, scheme = _cut_bonds(mol)
    if not bonds:
        return None, (
            "Nothing to cut: the ligand has no BRICS or RECAP bond and no acyclic "
            "single bond between two substituted heavy atoms. A single fused ring "
            "system cannot be carved, and a scaffold hop off one has to replace "
            "the ring rather than re-bridge its pieces."
        )

    fragmented = Chem.FragmentOnBonds(mol, bonds, addDummies=False)
    raw_groups = [set(g) for g in Chem.GetMolFrags(fragmented, asMols=False, sanitizeFrags=False)]
    groups = _absorb_small_groups(mol, raw_groups, bonds, min_heavy_atoms)

    pieces: list[Piece] = []
    remnants: list[dict[str, Any]] = []
    conformer = mol.GetConformer()
    total_heavy = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)

    for index, group in enumerate(groups):
        heavy_indices = [i for i in group if mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
        if not heavy_indices:
            continue

        # How many bonds the cut took from each surviving atom, so the piece can
        # be given the hydrogens that replace them.
        lost: dict[int, int] = {}
        cut_count = 0
        for bond_idx in bonds:
            bond = mol.GetBondWithIdx(bond_idx)
            begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if (begin in group) == (end in group):
                continue
            cut_count += 1
            inside = begin if begin in group else end
            lost[inside] = lost.get(inside, 0) + 1

        centroid = np.mean(
            [list(conformer.GetAtomPosition(i)) for i in heavy_indices], axis=0
        )
        try:
            sdf, smiles, heavy = _piece_sdf(mol, group, lost, f"piece_{index}")
        except Exception as exc:  # noqa: BLE001 - one bad piece must not lose the rest
            logger.warning("Piece %d could not be written: %s", index, exc)
            continue

        record = Piece(
            index=index,
            smiles=smiles,
            heavy_atoms=heavy,
            atom_indices=sorted(heavy_indices),
            centroid=list(centroid),
            sdf=sdf,
            cut_bonds=cut_count,
        )
        if heavy < min_heavy_atoms:
            remnants.append(record.to_dict())
        else:
            pieces.append(record)

    if not pieces:
        return None, (
            f"Every piece came out below {min_heavy_atoms} heavy atoms. The cut was "
            f"too fine to leave anything worth pinning; raise min_heavy_atoms or "
            f"carve a larger ligand."
        )

    records = list(contacts or []) + [{"key": key} for key in (contact_keys or [])]
    unattributed = _attribute_contacts(
        mol, pieces, records, _residue_atoms(complex_pdb, ligand_chain)
    )
    pieces.sort(key=lambda p: (-len(p.contacts), -p.heavy_atoms))

    oversized = [
        p.index for p in pieces if total_heavy and p.heavy_atoms / total_heavy > LARGE_FRAGMENT_FRACTION
    ]

    warnings: list[str] = list(chain_warnings)
    if len(pieces) == 1 and pieces[0].index in oversized:
        # Three shapes land here and all mean the same thing. A macrocycle opens
        # rather than separating, because cutting one ring bond leaves a single
        # linear piece. A fused system has no cut at all. A ring with only
        # trivial substituents loses them to absorption. In every case nothing
        # was removed, so there is nothing to re-bridge.
        warnings.append(
            f"The only piece is {pieces[0].heavy_atoms} of {total_heavy} heavy "
            f"atoms, so nothing was actually removed. A macrocycle opens without "
            f"separating, a fused system has nowhere to cut, and trivial "
            f"substituents are absorbed back. Re-bridging cannot change this "
            f"scaffold -- the ring system itself has to be replaced."
        )
    elif oversized:
        warnings.append(
            f"Piece(s) {oversized} are more than "
            f"{LARGE_FRAGMENT_FRACTION:.0%} of the ligand. Keeping one is a "
            f"decoration, not a scaffold hop, and will not clear a similarity "
            f"ceiling."
        )
    if total_heavy > 150:
        warnings.append(
            f"This ligand has {total_heavy} heavy atoms, so it is a peptide or a "
            f"macromolecule rather than a small molecule. The pieces are real but "
            f"the usual scaffold-hop reasoning does not apply at this size."
        )

    bearing_pieces = [p for p in pieces if p.contacts]
    contact_piece_gaps: list[dict[str, Any]] = []
    for i in range(len(bearing_pieces)):
        for j in range(i + 1, len(bearing_pieces)):
            pa, pb = bearing_pieces[i], bearing_pieces[j]
            dist = float(np.linalg.norm(np.asarray(pa.centroid) - np.asarray(pb.centroid)))
            contact_piece_gaps.append(
                {
                    "piece_a": pa.index,
                    "piece_b": pb.index,
                    "centroid_distance_A": round(dist, 2),
                }
            )

    return {
        "ligand_identifier": ligand_id,
        "ligand_smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
        "ligand_heavy_atoms": total_heavy,
        "cut_scheme": scheme,
        "bonds_cut": len(bonds),
        "pieces": [piece.to_dict() for piece in pieces],
        "remnants": remnants,
        "contact_bearing": [p.index for p in pieces if p.contacts],
        "contact_piece_gaps": contact_piece_gaps,
        "unattributed_contacts": unattributed,
        "oversized_pieces": oversized,
        "warnings": warnings,
    }, None
