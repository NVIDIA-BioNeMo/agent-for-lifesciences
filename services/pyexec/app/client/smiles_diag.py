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

"""SMILES/SDF diagnostics, functional group description, and stability checks."""

import re
from typing import Any, Optional

from .errors import AevomError

# Hydrogen counts written as if they were atoms. SMILES infers hydrogen, so `NH`
# is nitrogen followed by hydrogen-the-element and `CH3` is carbon followed by
# three hydrogens -- neither of which is what anyone means. Measured across 2759
# molecules an agent wrote by hand into this sandbox, this was the single largest
# cause of an unparseable string: 137 of 318 failures.
# Hydrogen is not in the organic subset: outside square brackets there is no
# valid SMILES in which a bare H appears, so finding one is proof rather than
# suspicion. Reporting the atom in front of it turns the message from a rule
# into the reader's own mistake -- "NH is not an atom" rather than "H is not
# allowed here".
_ELEMENTS_BEFORE_H = ("Br", "Cl", "N", "O", "S", "P", "C", "F", "I", "B")

# Outside square brackets SMILES admits only the organic subset -- B C N O P S
# F Cl Br I and their aromatic lower-case forms -- so the letters that can
# legally appear there are a short, closed list. Inside brackets any element
# symbol goes, which is why this is only ever applied outside them.
_ORGANIC_SUBSET_CHARS = set("BCNOPSFIlrbcnops")
_STRUCTURAL_CHARS = set("0123456789()=#-+\\/@.%*$:~[]")

# Group formulas, which read correctly to a chemist and are not SMILES.
_GROUP_FORMULAS = {
    "CF3": "C(F)(F)F -- and FC(F)(F)c1... when attached, not C(F)(F)Fc1...",
    "OMe": "OC",
    "OEt": "OCC",
    "NMe2": "N(C)C",
    "Me": "C",
    "Et": "CC",
    "Ph": "c1ccccc1",
    "Ac": "C(C)=O",
    "CCl3": "C(Cl)(Cl)Cl",
    "NO2": "[N+](=O)[O-]",
    "SO2": "S(=O)=O",
    "SO3H": "S(=O)(=O)O",
    "COOH": "C(=O)O",
    "CONH2": "C(N)=O",
    "OCF3": "OC(F)(F)F",
}


def _bare_hydrogen(smiles: str) -> Optional[tuple[str, str]]:
    """The first H outside square brackets, with whatever element precedes it."""
    depth = 0
    for index, character in enumerate(smiles):
        if character == "[":
            depth += 1
        elif character == "]":
            depth = max(0, depth - 1)
        elif character == "H" and depth == 0:
            preceding = ""
            for element in _ELEMENTS_BEFORE_H:
                if smiles[:index].endswith(element):
                    preceding = element
                    break
            trailing = smiles[index + 1 : index + 2]
            token = preceding + "H" + (trailing if trailing.isdigit() else "")
            return token, preceding
    return None


def _unbalanced_ring_digit(smiles: str) -> Optional[str]:
    """The first ring-closure digit opened an odd number of times, if any."""
    counts: dict[str, int] = {}
    index = 0
    while index < len(smiles):
        character = smiles[index]
        if character == "[":
            closing = smiles.find("]", index)
            index = len(smiles) if closing < 0 else closing + 1
            continue
        if character == "%" and smiles[index + 1 : index + 3].isdigit():
            counts[smiles[index : index + 3]] = counts.get(smiles[index : index + 3], 0) + 1
            index += 3
            continue
        if character.isdigit():
            counts[character] = counts.get(character, 0) + 1
        index += 1
    for digit, count in counts.items():
        if count % 2:
            return digit
    return None


# Groups that do not survive contact with water, and so are not substituents any
# lead-optimisation campaign can propose. This list exists because the enumerator
# makes them by accident: a one-cut swap is blind to what it is attaching to, so
# cutting the O-CH3 bond of an anisole and re-attaching "F" from the default
# substituent list yields Ar-O-F, an aryl hypofluorite. Measured over four
# ordinary motifs -- anisole, thioanisole, phenol, a cyclopropylamide -- 31 of
# 269 enumerated analogues (12%) carried one of these, and PAINS, Brenk and NIH
# alert catalogues pass every one.
#
# Deliberately short. Hydrazides, hydroxylamines and cyclic endoperoxides are
# all real drug chemistry (isoniazid, artemisinin), so they are not here; the
# cost of refusing a molecule someone wanted is higher than the cost of letting
# an unusual one through. What is here cannot be isolated at all.
UNSTABLE_GROUPS = (
    ("hypohalite (O-halogen)", "[OX2]-[F,Cl,Br,I]"),
    ("sulfenyl halide (S-halogen)", "[SX2]-[F,Cl,Br,I]"),
    ("N-halamine (N-halogen)", "[NX3]-[F,Cl,Br,I]"),
    ("acyl halide", "[CX3](=O)-[F,Cl,Br,I]"),
    ("acyclic peroxide", "[OX2R0]-[OX2R0]"),
    ("anhydride", "[CX3](=O)-[OX2]-[CX3]=O"),
)

_UNSTABLE_PATTERNS: list = []


def _unstable_patterns() -> list:
    """Compile the alert SMARTS once, on first use."""
    global _UNSTABLE_PATTERNS
    if not _UNSTABLE_PATTERNS:
        from rdkit import Chem

        _UNSTABLE_PATTERNS = [
            (name, Chem.MolFromSmarts(smarts)) for name, smarts in UNSTABLE_GROUPS
        ]
    return _UNSTABLE_PATTERNS


def unstable_group(mol_or_smiles: Any) -> Optional[str]:
    """Name the non-isolable group in a molecule, or None if there is none.

    Args:
        mol_or_smiles: An RDKit Mol or a SMILES string.

    Returns:
        The name of the first group from :data:`UNSTABLE_GROUPS` found, or None.

    Example:
        aevom.unstable_group("FOc1ccccc1")   # 'hypohalite (O-halogen)'
        aevom.unstable_group("COc1ccccc1")   # None
    """
    from rdkit import Chem

    mol = (
        Chem.MolFromSmiles(mol_or_smiles)
        if isinstance(mol_or_smiles, str)
        else mol_or_smiles
    )
    if mol is None:
        return None
    for name, pattern in _unstable_patterns():
        if pattern is not None and mol.HasSubstructMatch(pattern):
            return name
    return None


# What a molecule is made of, named. The order matters: the first pattern that
# matches an atom set wins, so the specific forms come before the general ones
# (a sulfonamide before an amine, a carboxylic acid before a hydroxyl).
FUNCTIONAL_GROUPS = (
    # Groups that cannot be isolated, first, because naming them is the point.
    ("aryl hypohalite (O-halogen)", "[OX2]-[F,Cl,Br,I]"),
    ("sulfenyl halide (S-halogen)", "[SX2]-[F,Cl,Br,I]"),
    ("N-halamine (N-halogen)", "[NX3]-[F,Cl,Br,I]"),
    ("acyl halide", "[CX3](=O)-[F,Cl,Br,I]"),
    ("acyclic peroxide", "[OX2R0]-[OX2R0]"),
    ("anhydride", "[CX3](=O)-[OX2]-[CX3]=O"),
    ("gem-halohydrin", "[OX2H]-[CX4]([F,Cl,Br,I])"),
    ("alpha-halo amine", "[NX3;!$(N[CX3]=O)]-[CX4]-[F,Cl,Br,I]"),
    ("hemiaminal", "[NX3]-[CX4;H1,H2]-[OX2H]"),
    ("hemiacetal", "[OX2]-[CX4;H1]-[OX2H]"),
    # Ordinary medicinal chemistry.
    ("sulfonamide", "[SX4](=O)(=O)[NX3]"),
    ("sulfone", "[SX4](=O)(=O)[#6]"),
    ("sulfoxide", "[SX3](=O)[#6]"),
    ("carboxylic acid", "[CX3](=O)[OX2H1]"),
    ("ester", "[CX3](=O)[OX2H0][#6]"),
    ("carbamate", "[NX3][CX3](=O)[OX2H0]"),
    ("urea", "[NX3][CX3](=O)[NX3]"),
    ("amide", "[NX3][CX3](=O)[#6]"),
    ("aldehyde", "[CX3H1](=O)[#6]"),
    ("ketone", "[#6][CX3](=O)[#6]"),
    ("nitrile", "[NX1]#[CX2]"),
    ("nitro", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    ("guanidine", "[NX3][CX3](=[NX2])[NX3]"),
    ("amidine", "[NX3][CX3]=[NX2]"),
    ("aniline", "[NX3;H2,H1,H0][c]"),
    ("phenol", "[OX2H][c]"),
    ("alcohol", "[OX2H][CX4]"),
    ("aryl ether", "[OX2]([#6])[c]"),
    ("ether", "[OX2]([CX4])[CX4]"),
    ("thioether", "[SX2]([#6])[#6]"),
    ("thiol", "[SX2H]"),
    ("tertiary amine", "[NX3;H0;!$(N[CX3]=[O,N,S]);!$(N[a])]"),
    ("secondary amine", "[NX3;H1;!$(N[CX3]=[O,N,S]);!$(N[a])]"),
    ("primary amine", "[NX3;H2;!$(N[CX3]=[O,N,S]);!$(N[a])]"),
    # Named, not refused: these are isolable, and some are drugs.
    ("benzylic halide", "[c][CX4;H1,H2][F,Cl,Br,I]"),
    ("alpha-halo ether", "[OX2][CX4;H1,H2][F,Cl,Br,I]"),
    ("trifluoromethyl", "[CX4](F)(F)F"),
    ("aryl fluoride", "[c][F]"),
    ("aryl chloride", "[c][Cl]"),
    ("aryl bromide", "[c][Br]"),
    ("alkyl halide", "[CX4][F,Cl,Br,I]"),
    ("alkyne", "[CX2]#[CX2]"),
    ("alkene", "[CX3]=[CX3]"),
)

_GROUP_PATTERNS: list = []


def _group_patterns() -> list:
    global _GROUP_PATTERNS
    if not _GROUP_PATTERNS:
        from rdkit import Chem

        _GROUP_PATTERNS = [
            (name, Chem.MolFromSmarts(smarts)) for name, smarts in FUNCTIONAL_GROUPS
        ]
    return _GROUP_PATTERNS


def describe_molecule(mol_or_smiles: Any) -> dict:
    """Say what a molecule is actually made of, so it need not be read by eye.

    A SMILES string is not legible. ``OC(F)(F)c1ccccc1`` and
    ``C(F)(F)Oc1ccccc1`` differ by which atom carries the ring, and in traces of
    real runs an agent wrote the first while describing the second -- shipping a
    gem-fluorohydrin it believed was a difluoromethyl ether. Both parse, both
    clear every drug-likeness gate, and nothing downstream disagrees. This
    returns the graph's own account of itself: formula, rings, and the groups
    present by name, with the non-isolable ones named first.

    Args:
        mol_or_smiles: An RDKit Mol or a SMILES string.

    Returns:
        ``{"formula", "heavy_atoms", "rings", "groups", "unstable"}`` where
        ``rings`` describes each ring system and ``groups`` is a list of names.

    Raises:
        AevomError: If the input is not a valid molecule.

    Example:
        d = aevom.describe_molecule("OC(F)(F)c1ccccc1")
        print(d["groups"])     # ['gem-halohydrin', 'alcohol', ...]
        print(d["unstable"])   # None here -- it is odd, not impossible
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    if isinstance(mol_or_smiles, str):
        mol = Chem.MolFromSmiles(mol_or_smiles)
        if mol is None:
            raise AevomError(
                f"Invalid SMILES: {mol_or_smiles!r}\n{diagnose_smiles(mol_or_smiles)}"
            )
    else:
        mol = mol_or_smiles
    if mol is None:
        raise AevomError("Cannot describe None")

    rings = []
    ring_info = mol.GetRingInfo()
    for atoms in ring_info.AtomRings():
        aromatic = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in atoms)
        hetero = sorted(
            {
                mol.GetAtomWithIdx(i).GetSymbol()
                for i in atoms
                if mol.GetAtomWithIdx(i).GetSymbol() != "C"
            }
        )
        rings.append(
            {
                "size": len(atoms),
                "aromatic": aromatic,
                "heteroatoms": hetero,
                "atoms": list(atoms),
            }
        )
    rings.sort(key=lambda r: (-r["size"], r["aromatic"]))

    groups: list[str] = []
    for name, pattern in _group_patterns():
        if pattern is not None and mol.HasSubstructMatch(pattern):
            groups.append(name)

    return {
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "rings": rings,
        "groups": groups,
        "unstable": unstable_group(mol),
    }


def diagnose_smiles(smiles: str) -> str:
    """Say what is wrong with a SMILES string, in the terms that made it wrong.

    RDKit answers "is this a molecule" with ``None``, which is the right answer
    to that question and no help with the next one. Every message here names a
    mistake that was actually made: these five classes account for all 318
    unparseable structures in a 2759-molecule sample of agent-written SMILES.

    Args:
        smiles: The string that failed to parse.

    Returns:
        One sentence naming the defect, and where possible what to write
        instead. Falls back to a general description when nothing matches.
    """
    try:
        from rdkit import Chem
    except ImportError:  # pragma: no cover - RDKit is always present in pyexec
        return "RDKit is not available, so the string could not be diagnosed."

    raw = Chem.MolFromSmiles(smiles, sanitize=False)
    if raw is not None:
        # The syntax is fine; chemistry failed. RDKit will say which atoms.
        for problem in Chem.DetectChemistryProblems(raw):
            kind = problem.GetType()
            if kind in ("KekulizeException", "AtomKekulizeException"):
                return (
                    f"{problem.Message()} A lowercase ring has to be a real "
                    "aromatic system: check that the ring closed with the atom "
                    "count you intended, and that any ring nitrogen bearing a "
                    "hydrogen is written [nH]. Editing a substituent on a ring "
                    "often drops or adds a ring atom by accident."
                )
            if kind == "AtomValenceException":
                return (
                    f"{problem.Message()} An atom has more bonds than it can "
                    "take, which usually means a group was written in the "
                    "direction it is spoken rather than the direction it bonds: "
                    "a trifluoromethyl on a ring is FC(F)(F)c1..., not "
                    "C(F)(F)Fc1..., which asks the carbon for a fifth bond."
                )
            return problem.Message()
        return "The string parsed but could not be sanitized."

    if re.search(r"\[#\d|\[[A-Za-z]+[XDHRvh]\d", smiles):
        return (
            "This is a SMARTS query pattern, not a SMILES string. SMARTS "
            "describes a set of molecules and is read by Chem.MolFromSmarts; "
            "a SMILES names one molecule."
        )

    if "..." in smiles:
        return "The string contains '...', so a placeholder was left in it."

    if len(smiles) > 25 and set(smiles) <= set("ACDEFGHIKLMNPQRSTVWY"):
        return (
            "This looks like a protein sequence in one-letter code, not a "
            "SMILES string."
        )

    bare = _bare_hydrogen(smiles)
    if bare:
        token, element = bare
        if element:
            return (
                f"'{token}' is not an atom. SMILES infers hydrogens, so the "
                f"element is written {element} on its own; spelling the "
                f"hydrogen out reads as {element} bonded to a separate hydrogen "
                f"atom, which leaves no bond for whatever comes next. Write "
                f"{element}, or [{token}] if the count really is being fixed."
            )
        return (
            "A bare H is not an atom in SMILES -- hydrogen is inferred, and is "
            "written [H] on the rare occasion it has to be explicit."
        )

    for formula, correct in _GROUP_FORMULAS.items():
        if formula in smiles:
            return (
                f"'{formula}' is a group formula, not SMILES. Write {correct}."
            )

    digit = _unbalanced_ring_digit(smiles)
    if digit:
        return (
            f"Ring-closure digit {digit} appears an odd number of times, so a "
            "ring was opened and never closed. Re-using a digit that is still "
            "open, or deleting one half of a pair while editing, both do this."
        )

    outside, depth = [], 0
    for character in smiles:
        if character == "[":
            depth += 1
        elif character == "]":
            depth = max(0, depth - 1)
        elif depth == 0:
            outside.append(character)
    stray = sorted(
        {c for c in outside if c not in _ORGANIC_SUBSET_CHARS and c not in _STRUCTURAL_CHARS}
    )
    if stray:
        shown = ", ".join(repr(c) for c in stray[:4])
        return (
            f"{shown} cannot appear in SMILES. A name like "
            "'methylcarboxamide' has to be written out as structure, and a "
            "placeholder atom is [*], not X or R."
        )

    if smiles.count("(") != smiles.count(")"):
        return "Unbalanced parentheses."
    if smiles.count("[") != smiles.count("]"):
        return "Unbalanced square brackets."

    return "Not parseable as SMILES."


def _looks_like_reference(value: Any) -> bool:
    """Whether a string is a storage reference rather than a molecule.

    A copy of the backend's reference shape (the sandbox cannot import it),
    including ``sdf_abc12345:3`` for one record of a multi-record SDF.
    """
    return bool(isinstance(value, str) and re.fullmatch(r"[a-z_]+_[0-9a-f]{8}(?::\d+)?", value))


def _sdf_record_count(sdf_text: str) -> int:
    """How many records RDKit's SDF reader finds, the same reader the backend indexes with."""
    from rdkit import Chem

    supplier = Chem.SDMolSupplier()
    supplier.SetData(sdf_text, sanitize=False, removeHs=False)
    return len(supplier)


def _multi_record_error(count: int, reference: Optional[str] = None) -> AevomError:
    if reference:
        return AevomError(
            f"'{reference}' holds {count} molecules, and this reads one. Load one "
            f"record as '{reference}:N' (1-{count}), or all of them with "
            f"aevom.load_sdf_records('{reference}')."
        )
    return AevomError(
        f"This SDF holds {count} molecules, and this reads one. Use "
        "aevom.load_sdf_records(ref) for every record, or Chem.SDMolSupplier() "
        "with SetData(text)."
    )
