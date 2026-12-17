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

"""Locating one pocket in two homologous receptors, and proving it is one pocket.

A selectivity score is a difference of two docking runs, so it is only worth
reading if both runs searched the corresponding site. The obvious way to arrange
that -- name the pocket residues once and look them up in both structures -- does
not survive contact with the PDB. Deposited numbering is per-entry, not per-
protein: 2X15 and 4O33 are both human PGK1 and their catalytic phenylalanine is
residue 242 in one and 241 in the other, while mouse PGK2 in 2PAA is offset again.
A residue number carried from one entry to another silently names a different
residue, and a box centred on it silently scores a different pocket.

So nothing here trusts a number across structures. A centre is derived inside one
structure, by a rule recorded alongside it -- the centroid of a bound ligand's
purine, or of residues named in that structure's own numbering -- and the claim
that two centres describe the same pocket is then *checked* rather than assumed,
by aligning the residue types lining each one. Two homologous pockets produce
near-identical linings, and the positions where they differ are exactly the
positions a selectivity argument rests on.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

logger = logging.getLogger(__name__)


class PocketError(ValueError):
    """A pocket could not be located, or located unambiguously."""


# The purine ring and its exocyclic amine, and nothing else. Centring on a whole
# ATP would put the box between the adenine cavity and the triphosphate arm,
# which is a third site that no inhibitor occupies.
ADENINE_ATOMS = frozenset(
    {"N1", "C2", "N3", "C4", "C5", "C6", "N6", "N7", "C8", "N9"}
)

# Hetero residues that are adenine-bearing cofactors, so can anchor the cavity.
NUCLEOTIDE_RESNAMES = frozenset({"ATP", "ADP", "AMP", "ANP", "AGS", "ACP", "APC"})

# Crystallisation additives and ions. Never a pocket anchor, and excluded from
# the ambiguity check below so their presence does not force the caller to
# disambiguate against a sulfate.
SOLVENT_RESNAMES = frozenset(
    {
        "HOH", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "PG4", "MPD", "TRS",
        "ACT", "FMT", "DMS", "IMD", "CIT", "MES", "EPE", "BME", "IOD",
        "CL", "NA", "MG", "K", "CA", "ZN", "MN", "FE", "NI", "CU", "CD",
    }
)

# How far from the centre a residue still counts as lining the cavity. Measured
# from the centre point, not from a ligand, so it has to clear the purine's own
# radius before it reaches any protein: at 5.5 A the first shell is missed
# entirely, including the residue the whole selectivity argument rests on. 7.5 A
# holds the first shell and stops short of the second. On 2X15 against 2PAA it
# reports 20 and 19 lining residues at 89% identity, and the only substitutions
# it names are PHE242/TYR241 -- the documented PGK1/PGK2 difference -- and one
# mouse-against-human VAL/ILE.
DEFAULT_LINING_RADIUS = 7.5

# Below this fraction of aligned-and-identical lining positions, two centres are
# not the same pocket and a difference of their docking scores means nothing.
# Homologs close enough for a selectivity campaign sit far above it: human PGK1
# against mouse PGK2 reaches 0.89 across their adenine cavities.
MIN_CORRESPONDENCE = 0.6

# Above this fraction of agreeing residue types at shared residue numbers, two
# entries are numbering the same protein the same way and positions can be
# paired by number. Measured, and the two cases separate so widely that the
# exact threshold does not matter: the three CACHE #7 files agree with each
# other at 0.87, while 2X15 against 2PAA reads 0.06 and 2X15 against 4O33 --
# both human PGK1, one offset by a residue -- reads 0.08.
SHARED_NUMBERING_AGREEMENT = 0.6

# Too few residues in common to conclude anything about numbering.
MIN_SHARED_RESIDUES = 50


@dataclass(frozen=True)
class PocketCenter:
    """A docking box centre, with the rule that produced it.

    ``rule`` and ``source`` are not decoration. A centre is the one input to a
    paired docking run that cannot be checked from the score afterwards, so it
    travels with its own derivation.
    """

    x: float
    y: float
    z: float
    rule: str
    source: str

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def describe(self) -> str:
        return (
            f"({self.x:.2f}, {self.y:.2f}, {self.z:.2f}) "
            f"from {self.rule} of {self.source}"
        )


@dataclass(frozen=True)
class LiningResidue:
    """One residue close enough to the centre to characterise the pocket."""

    chain: str
    number: int
    name: str
    distance: float

    def label(self) -> str:
        return f"{self.name}{self.number}"


@dataclass
class Correspondence:
    """Whether two centres describe the same pocket, and where they differ."""

    identity: float
    matched: int
    aligned: int
    substitutions: list[tuple[LiningResidue, LiningResidue]] = field(
        default_factory=list
    )
    unmatched_a: list[LiningResidue] = field(default_factory=list)
    unmatched_b: list[LiningResidue] = field(default_factory=list)
    label_a: str = "A"
    label_b: str = "B"

    @property
    def holds(self) -> bool:
        return self.identity >= MIN_CORRESPONDENCE

    def describe(self) -> str:
        lines = [
            f"Pocket correspondence {self.label_a} vs {self.label_b}: "
            f"{self.matched}/{self.aligned} lining positions identical "
            f"({self.identity:.0%})."
        ]
        if self.substitutions:
            swaps = ", ".join(
                f"{a.label()}/{b.label()}" for a, b in self.substitutions
            )
            lines.append(f"Substituted positions ({self.label_a}/{self.label_b}): {swaps}.")
        if self.unmatched_a:
            lines.append(
                f"Lining only in {self.label_a}: "
                + ", ".join(r.label() for r in self.unmatched_a)
            )
        if self.unmatched_b:
            lines.append(
                f"Lining only in {self.label_b}: "
                + ", ".join(r.label() for r in self.unmatched_b)
            )
        return " ".join(lines)


def parse_structure(content: str | bytes, name: str = "structure") -> Any:
    """Parse PDB or mmCIF text into a Biopython structure, format detected.

    Callers hold artifact content rather than files, and the two formats are
    told apart by their own markers rather than by a reference prefix, so a
    renamed or converted artifact still parses.
    """
    from Bio.PDB import MMCIFParser, PDBParser

    text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else content
    if not text.strip():
        raise PocketError(f"{name} is empty")

    is_cif = text.lstrip().startswith("data_") or "_atom_site." in text
    parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
    try:
        structure = parser.get_structure(name, io.StringIO(text))
    except Exception as exc:  # noqa: BLE001 - parser raises a wide range
        raise PocketError(f"Could not parse {name}: {exc}") from exc

    if not is_cif and not isinstance(structure.header.get("resolution"), (int, float)):
        refined = _refinement_resolution(text)
        if refined is not None:
            structure.header["resolution"] = refined

    try:
        return next(iter(structure))
    except StopIteration:
        raise PocketError(f"{name} contains no model") from None


#: ``REMARK 3`` is where a refinement program records the resolution it worked
#: to. Biopython's header parser reads only ``REMARK 2``, so a structure that
#: states its resolution this way -- which refined depositions do -- arrives
#: with ``resolution=None`` and silently escapes any check made against it.
#: Both CACHE #7 co-crystals do exactly that at 1.44 and 1.45 A.
_REMARK_3_RESOLUTION = re.compile(
    r"^REMARK\s+3\s+RESOLUTION RANGE HIGH\s*\(ANGSTROMS\)\s*:\s*([0-9.]+)",
    re.MULTILINE,
)


def _refinement_resolution(text: str) -> Optional[float]:
    """The working resolution from ``REMARK 3``, or None if it is not stated."""
    match = _REMARK_3_RESOLUTION.search(text)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value if 0.0 < value < 100.0 else None


def _hetero_residues(model: Any) -> list[tuple[str, Any]]:
    """Every non-solvent hetero residue, as (chain id, residue)."""
    found = []
    for chain in model:
        for residue in chain:
            if not residue.id[0].strip():
                continue
            if residue.get_resname().strip().upper() in SOLVENT_RESNAMES:
                continue
            found.append((chain.id, residue))
    return found


def ligand_center(
    model: Any,
    resname: Optional[str] = None,
    chain: Optional[str] = None,
    *,
    prefer_adenine: bool = True,
) -> PocketCenter:
    """Centre the box on a bound ligand, on its purine when it has one.

    Refuses rather than guesses when more than one candidate matches. 2X15
    carries ATP, ADP, 3PG and an inhibitor; picking the first would quietly
    choose the substrate site over the nucleotide site on a different entry
    with a different deposition order.
    """
    import numpy as np

    wanted = resname.strip().upper() if resname else None
    candidates = [
        (cid, res)
        for cid, res in _hetero_residues(model)
        if (wanted is None or res.get_resname().strip().upper() == wanted)
        and (chain is None or cid == chain)
    ]
    if wanted is None:
        candidates = [
            (cid, res)
            for cid, res in candidates
            if res.get_resname().strip().upper() in NUCLEOTIDE_RESNAMES
        ]

    if not candidates:
        present = sorted(
            {res.get_resname().strip().upper() for _, res in _hetero_residues(model)}
        )
        raise PocketError(
            f"No ligand matching {wanted or 'a nucleotide'} in this structure. "
            f"Present: {', '.join(present) or 'none'}."
        )
    if len(candidates) > 1:
        names = ", ".join(
            f"{cid}/{res.get_resname().strip()}{res.id[1]}" for cid, res in candidates
        )
        raise PocketError(
            f"{len(candidates)} ligands match: {names}. Name the resname and "
            "chain so the same site is chosen every run."
        )

    cid, residue = candidates[0]
    rname = residue.get_resname().strip().upper()
    atoms = [a for a in residue if a.get_name().strip().upper() in ADENINE_ATOMS]
    if prefer_adenine and len(atoms) >= 6:
        rule = "adenine centroid"
    else:
        atoms = list(residue)
        rule = "ligand centroid"
    if not atoms:
        raise PocketError(f"Ligand {cid}/{rname} has no atoms")

    centroid = np.array([a.coord for a in atoms], dtype=float).mean(axis=0)
    return PocketCenter(
        x=round(float(centroid[0]), 3),
        y=round(float(centroid[1]), 3),
        z=round(float(centroid[2]), 3),
        rule=rule,
        source=f"{rname} in chain {cid}",
    )


def residue_center(
    model: Any,
    numbers: Sequence[int],
    chain: Optional[str] = None,
) -> PocketCenter:
    """Centre the box on named residues, in *this* structure's own numbering.

    The fallback for an apo receptor. The numbers must have been read off this
    entry; see the module docstring for why carrying them from another one is
    the error this whole module is arranged to prevent.
    """
    import numpy as np

    wanted = set(numbers)
    if not wanted:
        raise PocketError("No residue numbers given")

    coords: list[Any] = []
    found: set[int] = set()
    used_chain = chain
    for ch in model:
        if chain is not None and ch.id != chain:
            continue
        for residue in ch:
            if residue.id[0] != " " or residue.id[1] not in wanted:
                continue
            found.add(residue.id[1])
            used_chain = used_chain or ch.id
            coords.extend(a.coord for a in residue)

    missing = sorted(wanted - found)
    if missing:
        raise PocketError(
            f"Residues {missing} are not present"
            + (f" in chain {chain}" if chain else "")
            + ". Residue numbering is per-entry; read the numbers off this "
            "structure rather than carrying them from another."
        )

    centroid = np.array(coords, dtype=float).mean(axis=0)
    return PocketCenter(
        x=round(float(centroid[0]), 3),
        y=round(float(centroid[1]), 3),
        z=round(float(centroid[2]), 3),
        rule="residue centroid",
        source=f"{len(found)} residues in chain {used_chain or '?'}",
    )


def pocket_lining(
    model: Any,
    center: PocketCenter,
    radius: float = DEFAULT_LINING_RADIUS,
    chain: Optional[str] = None,
) -> list[LiningResidue]:
    """Amino acids whose nearest atom is within ``radius`` of the centre.

    Measured from the centre point rather than from a ligand, so an apo and a
    holo structure are characterised the same way.
    """
    import numpy as np
    from Bio.PDB.Polypeptide import is_aa

    point = np.array(center.as_tuple(), dtype=float)
    lining: list[LiningResidue] = []
    for ch in model:
        if chain is not None and ch.id != chain:
            continue
        for residue in ch:
            if residue.id[0] != " " or not is_aa(residue, standard=True):
                continue
            coords = np.array([a.coord for a in residue], dtype=float)
            distance = float(np.linalg.norm(coords - point, axis=1).min())
            if distance <= radius:
                lining.append(
                    LiningResidue(
                        chain=ch.id,
                        number=int(residue.id[1]),
                        name=residue.get_resname().strip().upper(),
                        distance=round(distance, 2),
                    )
                )
    lining.sort(key=lambda r: (r.chain, r.number))
    return lining


def receptor_pdb(model: Any, keep: Optional[set] = None) -> str:
    """The protein, plus whatever residues ``keep`` names, as PDB text.

    A structure supplied as an artifact rather than fetched by id arrives as
    whatever the depositor built, which for a holo complex means the pocket is
    still occupied. Docking into it scores the leftover crystal ligand's
    shadow. ``fetch_and_clean_pdb`` does this for the id path; this is the
    same removal for the path where the caller brought their own file.

    ``keep`` is how the conserved waters get back in. One function rather than
    two, so that "which non-protein residues survive into the receptor" is
    decided in a single place instead of being a default in one helper and an
    argument in another.

    Selection is by residue identity rather than by the hetero flag, because
    the flag only reflects which record type the depositor used. CACHE #7's
    own ``PGK2_cmp21_1.pdb`` writes its chloride ions as ``ATOM`` records in a
    chain of their own, so a hetero-flag filter keeps them and Vina's receptor
    preparation then rejects the file outright -- ``atom type L is not a valid
    AutoDock type``, because it reads ``CL`` as carbon followed by something.
    """
    from Bio.PDB import PDBIO, Select
    from Bio.PDB.Polypeptide import is_aa

    kept = keep or frozenset()

    class ProteinOnly(Select):
        def accept_residue(self, residue):  # noqa: N802 - Biopython's name
            if residue.id[0] == " " and is_aa(residue, standard=True):
                return True
            return residue_key(residue) in kept

    writer = PDBIO()
    writer.set_structure(model)
    sink = io.StringIO()
    writer.save(sink, select=ProteinOnly())
    text = sink.getvalue()
    if "ATOM" not in text:
        raise PocketError("Nothing was left after filtering the receptor")
    return text


# --------------------------------------------------------------------------
# Waters
# --------------------------------------------------------------------------
#
# Stripping every water is the wrong default for this pocket and measurably so.
# On the CACHE #7 controls, redocking each compound into its own crystal
# structure misses by 4.8 and 7.6 A dry, and two conserved waters bring those
# to 1.8 and 2.0. CACHE's own description says water mediates key interactions
# here, and the numbers agree.
#
# Two, though -- not the 476 to 781 each file carries. Keeping all of them
# fills the cavity and leaves the ligand nowhere to sit. What is worth keeping
# is the structurally bound water: the same water, in the same place, in every
# structure of the site, which two co-crystals can establish between them.

WATER_RESNAMES = frozenset({"HOH", "WAT", "H2O", "DOD"})

# How close two waters must sit, once the structures are superposed, to be the
# same water. Inside a hydrogen bond and wider than the coordinate error of
# structures at this resolution.
WATER_AGREEMENT = 1.5

# How far from the solved ligand a water still belongs to the site. Measured
# from the ligand's atoms when one is available, because these ligands are
# extended -- a water hydrogen-bonded to one end of compound 47 sits 10 A from
# the centroid, so a radius about the centre either misses it or sweeps in a
# shell of bulk solvent to catch it.
WATER_LIGAND_RADIUS = 5.0

# The fallback, from the pocket centre, when no ligand anchors the site.
WATER_POCKET_RADIUS = 8.0

# Backbone atoms needed before a superposition is worth trusting.
MIN_SUPERPOSITION_ATOMS = 50


def residue_key(residue: Any) -> tuple:
    """A residue identity that survives being re-parented.

    Not ``get_full_id()``. ``PDBIO.set_structure`` wraps a bare model in a
    fresh structure, which changes every residue's full id *and* the value is
    cached, so a key taken before writing never matches the one seen during
    it -- and the only symptom is that the residues quietly fail to be
    written. Chain id and residue id are properties of the residue itself.
    """
    chain = residue.get_parent()
    return (getattr(chain, "id", None), residue.id)


def waters(model: Any) -> list[Any]:
    """Every water in the model, from every chain.

    Deliberately not scoped to the protein's chain. All three CACHE #7 files
    deposit their waters in a chain of their own -- S, and F as well in cmp21 --
    so a search restricted to the protein chain finds none of them and reports
    a dry structure that is not dry.
    """
    return [
        residue
        for chain in model
        for residue in chain
        if residue.get_resname().strip().upper() in WATER_RESNAMES
    ]


def superpose_backbone(
    mobile: Any,
    reference: Any,
    chain_mobile: Optional[str] = None,
    chain_reference: Optional[str] = None,
) -> tuple[Any, float, int]:
    """Rotation and translation carrying the mobile frame onto the reference.

    On alpha carbons at shared residue numbers, so it is only meaningful when
    the two entries share a numbering. Callers check that with
    :func:`numbering_is_shared` first.

    Returns ``((rotation, translation), rms, atoms_used)``.
    """
    from Bio.PDB import Superimposer

    shared = set(residue_types(mobile, chain_mobile)) & set(
        residue_types(reference, chain_reference)
    )

    def alphas(model: Any, chain: Optional[str]) -> dict[int, Any]:
        return {
            residue.id[1]: residue["CA"]
            for ch in model
            if chain is None or ch.id == chain
            for residue in ch
            if residue.id[0] == " " and residue.id[1] in shared and "CA" in residue
        }

    mobile_ca = alphas(mobile, chain_mobile)
    reference_ca = alphas(reference, chain_reference)
    common = sorted(set(mobile_ca) & set(reference_ca))
    if len(common) < MIN_SUPERPOSITION_ATOMS:
        raise PocketError(
            f"Only {len(common)} backbone atoms in common, too few to superpose "
            "the two structures."
        )

    superimposer = Superimposer()
    superimposer.set_atoms(
        [reference_ca[n] for n in common], [mobile_ca[n] for n in common]
    )
    return superimposer.rotran, float(superimposer.rms), len(common)


def _superpose_pocket_backbone(
    mobile: Any,
    center_mobile: PocketCenter,
    reference: Any,
    center_reference: PocketCenter,
    chain_mobile: Optional[str] = None,
    chain_reference: Optional[str] = None,
    *,
    pocket_radius: float = 14.0,
    anchor_reference: Optional[Any] = None,
) -> tuple[Any, float, int]:
    """Pocket-local CA superposition carrying ``mobile`` onto ``reference``.

    Whole-chain superposition shears conserved pocket waters when two paralogs
    or conformational states differ by an inter-domain hinge rotation (for
    example, PGK2 vs PGK1 loses the conserved GLY313/LEU257 anchor waters under
    a whole-chain fit). Fitting on aligned pocket CAs keeps both water frames
    locked to the binding cavity; falls back to :func:`superpose_backbone` if
    fewer than 6 pocket CA pairs are available.
    """
    import numpy as np
    from Bio.PDB import Superimposer
    from Bio.PDB.Polypeptide import is_aa

    def _ordered_ca(model: Any, chain: Optional[str]) -> list[tuple[int, str, Any]]:
        out: list[tuple[int, str, Any]] = []
        seen: set[int] = set()
        for ch in model:
            if chain is not None and ch.id != chain:
                continue
            for residue in ch:
                if residue.id[0] != " " or not is_aa(residue, standard=True) or "CA" not in residue:
                    continue
                resnum = int(residue.id[1])
                if resnum in seen:
                    continue
                seen.add(resnum)
                out.append((resnum, residue.get_resname().strip().upper(), residue["CA"]))
        return out

    ref_cas = _ordered_ca(reference, chain_reference)
    mob_cas = _ordered_ca(mobile, chain_mobile)

    paired: list[tuple[Any, Any]] = []
    if numbering_is_shared(reference, mobile, chain_reference, chain_mobile):
        mob_by_num = {num: ca for num, _, ca in mob_cas}
        for num, _, ref_ca in ref_cas:
            if num in mob_by_num:
                paired.append((ref_ca, mob_by_num[num]))
    elif len(ref_cas) >= 6 and len(mob_cas) >= 6:
        from Bio.Align import PairwiseAligner

        seq_ref = "".join(_one_letter(rn) for _, rn, _ in ref_cas)
        seq_mob = "".join(_one_letter(rn) for _, rn, _ in mob_cas)
        aligner = PairwiseAligner(
            mode="global",
            match_score=2.0,
            mismatch_score=-1.0,
            open_gap_score=-3.0,
            extend_gap_score=-0.5,
        )
        aln = aligner.align(seq_ref, seq_mob)[0]
        for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
            for i, j in zip(range(a0, a1), range(b0, b1)):
                paired.append((ref_cas[i][2], mob_cas[j][2]))

    ref_point = np.array(center_reference.as_tuple(), dtype=float)
    anchor_pts = (
        None
        if anchor_reference is None
        else np.asarray(anchor_reference, dtype=float)
    )
    pocket_pairs: list[tuple[Any, Any]] = []
    for ref_ca, mob_ca in paired:
        coord = np.asarray(ref_ca.coord, dtype=float)
        if anchor_pts is not None and anchor_pts.size:
            in_pocket = float(np.linalg.norm(anchor_pts - coord, axis=1).min()) <= 12.0
        else:
            in_pocket = float(np.linalg.norm(coord - ref_point)) <= pocket_radius
        if in_pocket:
            pocket_pairs.append((ref_ca, mob_ca))

    if len(pocket_pairs) < 6:
        return superpose_backbone(mobile, reference, chain_mobile, chain_reference)

    superimposer = Superimposer()
    superimposer.set_atoms(
        [ref_ca for ref_ca, _ in pocket_pairs],
        [mob_ca for _, mob_ca in pocket_pairs],
    )
    return superimposer.rotran, float(superimposer.rms), len(pocket_pairs)


def shared_waters(
    model_a: Any,
    center_a: PocketCenter,
    model_b: Any,
    center_b: PocketCenter,
    chain_a: Optional[str] = None,
    chain_b: Optional[str] = None,
    radius: float = WATER_POCKET_RADIUS,
    anchor_a: Optional[Any] = None,
    anchor_b: Optional[Any] = None,
) -> tuple[set, set]:
    """Site waters present in both structures, named in each one's own frame.

    Returns the two sets of residue identifiers to keep. Deliberately
    symmetric: a water kept on one side and not the other would change the
    receptor on one side only, and the whole point of this workflow is that
    the two docking runs differ by the protein and nothing else. A water
    present in one pocket and absent from the other may well be a real
    selectivity determinant, but it cannot be used as one by a method that
    treats water as part of a rigid receptor.
    """
    import numpy as np

    (rotation, translation), _rms, _n = _superpose_pocket_backbone(
        model_b,
        center_b,
        model_a,
        center_a,
        chain_b,
        chain_a,
        pocket_radius=max(14.0, radius + 4.0),
        anchor_reference=anchor_a,
    )

    def site(
        model: Any, center: PocketCenter, anchor: Optional[Any]
    ) -> list[tuple[Any, Any]]:
        point = np.array(center.as_tuple(), dtype=float)
        atoms = None if anchor is None else np.asarray(anchor, dtype=float)
        found = []
        for water in waters(model):
            position = np.array(
                [atom.coord for atom in water], dtype=float
            ).mean(axis=0)
            if atoms is not None and atoms.size:
                belongs = (
                    float(np.linalg.norm(atoms - position, axis=1).min())
                    <= WATER_LIGAND_RADIUS
                )
            else:
                belongs = float(np.linalg.norm(position - point)) <= radius
            if belongs:
                found.append((water, position))
        return found

    site_a = site(model_a, center_a, anchor_a)
    site_b = [
        (water, np.dot(position, rotation) + translation)
        for water, position in site(model_b, center_b, anchor_b)
    ]

    keep_a: set = set()
    keep_b: set = set()
    for water_a, position_a in site_a:
        nearest, distance = None, None
        for water_b, position_b in site_b:
            gap = float(np.linalg.norm(position_b - position_a))
            if distance is None or gap < distance:
                nearest, distance = water_b, gap
        if nearest is not None and distance is not None and distance <= WATER_AGREEMENT:
            keep_a.add(residue_key(water_a))
            keep_b.add(residue_key(nearest))
    return keep_a, keep_b


def residue_types(model: Any, chain: Optional[str] = None) -> dict[int, str]:
    """Residue number to residue name, for one chain or all of them."""
    from Bio.PDB.Polypeptide import is_aa

    types: dict[int, str] = {}
    for ch in model:
        if chain is not None and ch.id != chain:
            continue
        for residue in ch:
            if residue.id[0] != " " or not is_aa(residue, standard=True):
                continue
            types.setdefault(int(residue.id[1]), residue.get_resname().strip().upper())
    return types


def numbering_is_shared(
    model_a: Any,
    model_b: Any,
    chain_a: Optional[str] = None,
    chain_b: Optional[str] = None,
) -> bool:
    """Whether two entries number the same protein the same way.

    Decided from the whole chain rather than from the pocket, because the
    pocket is too small a sample to tell a shared numbering from a coincidence.
    Two homologs that share numbering agree at most positions and differ at the
    handful that make them different proteins; two that do not share it
    disagree almost everywhere, since an offset of one compares unrelated
    residues.
    """
    types_a = residue_types(model_a, chain_a)
    types_b = residue_types(model_b, chain_b)
    common = set(types_a) & set(types_b)
    if len(common) < MIN_SHARED_RESIDUES:
        return False
    agreeing = sum(1 for n in common if types_a[n] == types_b[n])
    return agreeing / len(common) >= SHARED_NUMBERING_AGREEMENT


def _one_letter(name: str) -> str:
    from Bio.PDB.Polypeptide import index_to_one, three_to_index

    try:
        return index_to_one(three_to_index(name))
    except Exception:  # noqa: BLE001 - non-standard residue
        return "X"


def compare_linings(
    a: Iterable[LiningResidue],
    b: Iterable[LiningResidue],
    label_a: str = "A",
    label_b: str = "B",
    model_a: Optional[Any] = None,
    model_b: Optional[Any] = None,
    chain_a: Optional[str] = None,
    chain_b: Optional[str] = None,
) -> Correspondence:
    """Check that two linings are the same pocket, and name where they differ.

    Two ways to pair the positions, because there are two situations.

    When the structures share a numbering -- which is checked against the whole
    chain, not assumed -- positions are paired by residue number. This is the
    only approach that survives the linings themselves differing, and they do:
    two co-crystals of the same pocket hold ligands of different sizes, so the
    shells they define are not the same set of residues. Pairing by number also
    lets a position be looked up in the *structure* when it is absent from one
    lining, which is how the substitution that matters stays visible.

    Otherwise the residue-type strings are aligned, because the numbering
    cannot be trusted to mean the same thing in both and a one-residue
    deposition offset would read as a total mismatch.

    Either way, the substitutions are the interesting output and not merely a
    sanity check: they are the only positions at which a ligand can tell the
    two receptors apart.
    """
    rows_a = list(a)
    rows_b = list(b)
    if not rows_a or not rows_b:
        return Correspondence(
            identity=0.0,
            matched=0,
            aligned=0,
            unmatched_a=rows_a,
            unmatched_b=rows_b,
            label_a=label_a,
            label_b=label_b,
        )

    if (
        model_a is not None
        and model_b is not None
        and numbering_is_shared(model_a, model_b, chain_a, chain_b)
    ):
        return _compare_by_number(
            rows_a, rows_b, model_a, model_b, chain_a, chain_b, label_a, label_b
        )
    return _compare_by_alignment(rows_a, rows_b, label_a, label_b)


def _compare_by_number(
    rows_a: list[LiningResidue],
    rows_b: list[LiningResidue],
    model_a: Any,
    model_b: Any,
    chain_a: Optional[str],
    chain_b: Optional[str],
    label_a: str,
    label_b: str,
) -> Correspondence:
    """Pair lining positions by residue number, over the union of both shells.

    The union rather than the intersection: a residue that lines one pocket and
    not the other is still a position the two structures can be compared at,
    and dropping it would hide exactly the case where a bulkier ligand pushes
    the shell off the residue that carries the selectivity.
    """
    types_a = residue_types(model_a, chain_a)
    types_b = residue_types(model_b, chain_b)
    by_number_a = {r.number: r for r in rows_a}
    by_number_b = {r.number: r for r in rows_b}

    matched = 0
    aligned = 0
    substitutions: list[tuple[LiningResidue, LiningResidue]] = []
    unmatched_a: list[LiningResidue] = []
    unmatched_b: list[LiningResidue] = []

    for number in sorted(set(by_number_a) | set(by_number_b)):
        name_a = types_a.get(number)
        name_b = types_b.get(number)
        if name_a is None or name_b is None:
            # Present in one structure and absent from the other -- a gap in
            # the model, not a substitution.
            if number in by_number_a and name_b is None:
                unmatched_a.append(by_number_a[number])
            if number in by_number_b and name_a is None:
                unmatched_b.append(by_number_b[number])
            continue

        aligned += 1
        if name_a == name_b:
            matched += 1
            continue
        here_a = by_number_a.get(number) or LiningResidue(
            chain_a or "?", number, name_a, float("nan")
        )
        here_b = by_number_b.get(number) or LiningResidue(
            chain_b or "?", number, name_b, float("nan")
        )
        substitutions.append((here_a, here_b))

    return Correspondence(
        identity=round(matched / aligned, 4) if aligned else 0.0,
        matched=matched,
        aligned=aligned,
        substitutions=substitutions,
        unmatched_a=unmatched_a,
        unmatched_b=unmatched_b,
        label_a=label_a,
        label_b=label_b,
    )


def _compare_by_alignment(
    rows_a: list[LiningResidue],
    rows_b: list[LiningResidue],
    label_a: str,
    label_b: str,
) -> Correspondence:
    """Pair lining positions by aligning their residue-type strings."""
    from Bio.Align import PairwiseAligner

    seq_a = "".join(_one_letter(r.name) for r in rows_a)
    seq_b = "".join(_one_letter(r.name) for r in rows_b)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.5
    alignment = aligner.align(seq_a, seq_b)[0]

    matched = 0
    aligned = 0
    substitutions: list[tuple[LiningResidue, LiningResidue]] = []
    paired_a: set[int] = set()
    paired_b: set[int] = set()
    for (start_a, end_a), (start_b, end_b) in zip(*alignment.aligned):
        for offset in range(end_a - start_a):
            i, j = start_a + offset, start_b + offset
            paired_a.add(i)
            paired_b.add(j)
            aligned += 1
            if rows_a[i].name == rows_b[j].name:
                matched += 1
            else:
                substitutions.append((rows_a[i], rows_b[j]))

    return Correspondence(
        identity=round(matched / aligned, 4) if aligned else 0.0,
        matched=matched,
        aligned=aligned,
        substitutions=substitutions,
        unmatched_a=[r for i, r in enumerate(rows_a) if i not in paired_a],
        unmatched_b=[r for j, r in enumerate(rows_b) if j not in paired_b],
        label_a=label_a,
        label_b=label_b,
    )


# Metal ions a receptor keeps by default, because the site needs them: a
# sulfonamide coordinates carbonic anhydrase's zinc, a kinase's phosphates the
# magnesium. The set fetch_and_clean_pdb keeps.
METAL_RESNAMES = frozenset({"ZN", "MG", "CA", "FE", "MN", "CU", "NI", "CO", "FE2", "FE3"})


def residue_label(residue: Any) -> str:
    """``A/HOH620``: chain, residue name, number and insertion code."""
    chain = residue.get_parent().id
    return f"{chain}/{residue.get_resname().strip()}{residue.id[1]}{residue.id[2].strip()}"


def _short_label(residue: Any) -> str:
    """``A/620``: the chain-and-number form, which callers also write."""
    return f"{residue.get_parent().id}/{residue.id[1]}{residue.id[2].strip()}"


def select_altloc(pdb_text: str, altloc: str = "A") -> str:
    """Resolve alternate locations by preferring ``altloc`` for every disordered atom.

    Atoms with blank altloc (``' '``) are kept unconditionally. For disordered atoms
    sharing ``(atom_name, resname, chain, resseq+icode)``, the conformer matching
    ``altloc`` is chosen when present; otherwise the highest-occupancy (or first)
    conformer is retained so no atom is ever dropped. The altloc column is cleared
    to ``' '`` so downstream docking engines (Vina, Meeko, GNINA) see a valid
    single-conformer receptor.
    """
    target = (altloc or "A").strip().upper()[:1]
    lines = pdb_text.splitlines()

    # First pass: determine which line index wins for each atom key.
    # Key omits resname so dual-identity microheterogeneity (e.g. A=SER / B=CYS at same resnum)
    # cannot leak both residues into the receptor.
    chosen_idx: dict[tuple[str, str, str], tuple[int, bool, float]] = {}
    for idx, line in enumerate(lines):
        if not (line.startswith(("ATOM", "HETATM")) and len(line) > 26):
            continue
        key = (line[12:16], line[21], line[22:27])
        alt = line[16].strip().upper()
        try:
            occ = float(line[54:60]) if len(line) >= 60 and line[54:60].strip() else 1.0
        except ValueError:
            occ = 1.0
        is_exact = alt == target or alt == ""
        prev = chosen_idx.get(key)
        if prev is None:
            chosen_idx[key] = (idx, is_exact, occ)
        else:
            _, prev_exact, prev_occ = prev
            if is_exact and not prev_exact:
                chosen_idx[key] = (idx, True, occ)
            elif not prev_exact and not is_exact and occ > prev_occ:
                chosen_idx[key] = (idx, False, occ)

    keep_indices = {entry[0] for entry in chosen_idx.values()}
    kept_serials: set[str] = {
        lines[i][6:11].strip() for i in keep_indices if len(lines[i]) >= 11
    }
    out: list[str] = []
    for idx, line in enumerate(lines):
        if line.startswith(("ATOM", "HETATM")) and len(line) > 26:
            if idx not in keep_indices:
                continue
            line = line[:16] + " " + line[17:]
        elif line.startswith("ANISOU") and len(line) >= 11:
            if line[6:11].strip() not in kept_serials:
                continue
            if len(line) > 16:
                line = line[:16] + " " + line[17:]
        out.append(line)
    return "\n".join(out) + "\n"


def _first_altloc_only(pdb_text: str) -> str:
    """One copy of each atom: the first alternate location written for it.

    PDBIO writes every alternate location, and the CACHE files carry two of
    most pocket side chains; two copies of an atom is not a receptor.
    """
    seen: set = set()
    out = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) > 26:
            key = (line[12:16], line[17:20], line[21], line[22:27])
            if key in seen:
                continue
            seen.add(key)
            line = line[:16] + " " + line[17:]
        out.append(line)
    return "\n".join(out) + "\n"


def pocket_altlocs(
    pdb_text: str,
    *,
    center: Optional[Sequence[float]] = None,
    radius_a: float = 8.0,
) -> dict[str, Any]:
    """Inspect alternate locations (altlocs) in a PDB structure or pocket sphere.

    Parses raw PDB records directly so no altloc conformer is hidden by default
    disordered-atom selection. Returns sorted altloc letters, affected residue
    labels (``chain/RESNUM``), and mean occupancies per altloc.
    """
    cx = cy = cz = 0.0
    use_sphere = center is not None and len(center) == 3
    if use_sphere:
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    r2 = float(radius_a) ** 2

    altloc_residues: dict[str, set[str]] = {}
    altloc_occs: dict[tuple[str, str], list[float]] = {}
    residue_altlocs: dict[str, set[str]] = {}

    for line in pdb_text.splitlines():
        if not (line.startswith(("ATOM", "HETATM")) and len(line) >= 54):
            continue
        alt = line[16].strip().upper()
        if not alt:
            continue
        resname = line[17:20].strip().upper()
        if resname in WATER_RESNAMES:
            continue
        if use_sphere:
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 > r2:
                continue
        chain = line[21].strip() or "_"
        resnum = line[22:27].strip()
        label = f"{chain}/{resname}{resnum}"
        try:
            occ = float(line[54:60]) if len(line) >= 60 and line[54:60].strip() else 1.0
        except ValueError:
            occ = 1.0
        altloc_residues.setdefault(alt, set()).add(label)
        altloc_occs.setdefault((alt, label), []).append(occ)
        residue_altlocs.setdefault(label, set()).add(alt)

    # Keep only residues that genuinely have >=2 alternate conformations
    multi_residues = {res for res, alts in residue_altlocs.items() if len(alts) >= 2}
    altlocs = sorted(
        alt for alt, res_set in altloc_residues.items() if (res_set & multi_residues)
    )
    mean_occ: dict[str, float] = {}
    for alt in altlocs:
        vals = [
            v
            for res in (altloc_residues[alt] & multi_residues)
            for v in altloc_occs.get((alt, res), [])
        ]
        if vals:
            mean_occ[alt] = round(sum(vals) / len(vals), 3)
    return {
        "altlocs": altlocs,
        "affected_residues": sorted(multi_residues),
        "residues_by_altloc": {
            alt: sorted(altloc_residues[alt] & multi_residues) for alt in altlocs
        },
        "mean_occupancy": mean_occ,
        "radius_a": radius_a if use_sphere else None,
    }


def extract_altloc_ensemble(
    pdb_text: str,
    *,
    center: Optional[Sequence[float]] = None,
    radius_a: float = 8.0,
    chains: Optional[list[str]] = None,
    keep: Optional[list[str]] = None,
    keep_waters: str = "",
    keep_metals: bool = True,
) -> list[dict[str, Any]]:
    """Build one clean receptor PDB per alternate-location conformer in the pocket.

    If the pocket contains disordered side chains (e.g. altloc ``A`` and ``B``),
    returns one entry per altloc with its prepared receptor PDB, affected residues,
    and mean crystallographic occupancy. If no disordered pocket residues exist,
    returns a single ``altloc="A"`` conformer.
    """
    info = pocket_altlocs(pdb_text, center=center, radius_a=radius_a)
    altlocs = info["altlocs"] or ["A"]
    model = parse_structure(pdb_text, "ensemble_src")
    conformers: list[dict[str, Any]] = []
    for alt in altlocs:
        rec_text, report = build_receptor(
            model,
            chains=chains,
            keep=keep,
            keep_waters=keep_waters,
            keep_metals=keep_metals,
            altloc=alt,
        )
        conformers.append(
            {
                "altloc": alt,
                "label": f"altloc_{alt}",
                "pdb_text": rec_text,
                "affected_residues": info["residues_by_altloc"].get(alt, []),
                "mean_occupancy": info["mean_occupancy"].get(alt, 1.0),
                "report": report,
            }
        )
    return conformers


def build_receptor(model: Any, chains: Optional[list[str]] = None, keep: Optional[list[str]] = None,
                   keep_waters: str = "", keep_metals: bool = True,
                   altloc: Optional[str] = None) -> tuple[str, dict[str, Any]]:
    """A docking receptor: protein, plus exactly the residues named in ``keep``.

    ``keep`` holds labels -- ``A/HOH620`` or ``A/620`` -- naming waters and any
    other hetero residue (a cofactor) to keep. ``keep_waters="all"`` keeps every
    water instead. Every label must name a residue that exists, or this refuses:
    a label that quietly failed to match would write a thinner receptor that
    still docks and still scores. Anything not named is removed, which is what
    strips a holo structure's ligand. The written text is re-read and checked
    before it is returned.
    """
    import copy

    model = copy.deepcopy(model)
    by_label: dict[str, list[Any]] = {}
    hetero = [r for ch in model for r in ch if r.id[0] != " " or r.get_resname().strip().upper() in WATER_RESNAMES]
    for residue in hetero:
        for label in {residue_label(residue), _short_label(residue)}:
            by_label.setdefault(label.upper(), []).append(residue)

    chosen: list[Any] = []
    missing, ambiguous = [], []
    for label in keep or []:
        found = by_label.get(str(label).strip().upper(), [])
        if not found:
            missing.append(label)
        elif len(found) > 1:
            ambiguous.append(label)
        else:
            chosen.append(found[0])
    if missing or ambiguous:
        water_labels = [residue_label(r) for r in hetero if r.get_resname().strip().upper() in WATER_RESNAMES]
        problems = []
        if missing:
            problems.append(f"no residue {', '.join(map(str, missing))}")
        if ambiguous:
            problems.append(f"{', '.join(map(str, ambiguous))} names more than one residue; use the "
                            "chain/RESNAME+number form")
        sample = ", ".join(water_labels[:20]) + (" ..." if len(water_labels) > 20 else "")
        raise PocketError(f"{'; '.join(problems)}. Waters in this structure: {sample or 'none'}.")

    if keep_waters == "all":
        chosen += [r for r in hetero if r.get_resname().strip().upper() in WATER_RESNAMES and r not in chosen]
    if keep_metals:
        chosen += [r for r in hetero if r.get_resname().strip().upper() in METAL_RESNAMES and r not in chosen]

    protein = [ch.id for ch in model if any(r.id[0] == " " for r in ch)]
    wanted = set(chains or protein)
    unknown = sorted(wanted - set(protein))
    if unknown:
        raise PocketError(f"no protein chain {', '.join(unknown)}; the structure has {', '.join(protein)}.")
    wanted |= {r.get_parent().id for r in chosen}
    for chain_id in [ch.id for ch in model if ch.id not in wanted]:
        model.detach_child(chain_id)

    keep_keys = {residue_key(r) for r in chosen}
    raw_text = receptor_pdb(model, keep_keys)
    text = select_altloc(raw_text, altloc) if altloc else _first_altloc_only(raw_text)
    written = parse_structure(text, "receptor")
    present = {residue_label(r) for ch in written for r in ch if r.id[0] != " "}
    lost = sorted(residue_label(r) for r in chosen if residue_label(r) not in present)
    if lost:
        raise PocketError(f"the receptor was written without {', '.join(lost)}; nothing was stored.")

    def kind(r: Any) -> str:
        name = r.get_resname().strip().upper()
        return "waters" if name in WATER_RESNAMES else "metals" if name in METAL_RESNAMES else "residues"

    report: dict[str, Any] = {"chains": sorted(wanted), "kept": {"waters": [], "metals": [], "residues": []},
                              "removed": {"waters": 0, "metals": 0, "residues": 0}}
    chosen_ids = {id(r) for r in chosen}
    for residue in hetero:
        if id(residue) in chosen_ids:
            report["kept"][kind(residue)].append(residue_label(residue))
        else:
            report["removed"][kind(residue)] += 1
    return text, report
