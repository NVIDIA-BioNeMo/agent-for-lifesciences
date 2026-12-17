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

"""Exceptions, residue tables, and Selection wrapper for the sandbox Aevom client."""

from typing import Optional


class AevomError(Exception):
    """Base exception for Aevom client errors."""

    pass


class ReferenceNotFoundError(AevomError):
    """Raised when a reference cannot be found in the data store."""

    pass


class AccessDeniedError(AevomError):
    """Raised when access to a reference is denied."""

    pass


class VisualizationError(AevomError):
    """Raised when visualization fails."""

    pass


class StorageError(AevomError):
    """Raised when storing data fails."""

    pass


class LigandNotPreparedError(AevomError):
    """A ligand residue could not be prepared; ``status`` says what is missing.

    ``needs_template`` (no hydrogens: ask the user for the compound), ``charge_needed``
    (ask for the net charge), ``template_mismatch``, ``hydrogens_incomplete``,
    ``ambiguous_residue``, ``not_found``. ``details`` carries the specifics, e.g. the
    mismatching atoms or the residue copies.
    """

    def __init__(self, message: str, status: str = "", details: Optional[dict] = None):
        super().__init__(message)
        self.status = status
        self.details = details or {}


# Heavy atoms in each standard residue. A residue with fewer selected atoms is
# partial. Mirrors api.selections.residues.STANDARD_HEAVY_ATOMS; the sandbox
# cannot import the backend, and a test keeps the two in step.
_STANDARD_HEAVY_ATOMS = {
    "ALA": 5, "ARG": 11, "ASN": 8, "ASP": 8, "CYS": 6,
    "GLN": 9, "GLU": 9, "GLY": 4, "HIS": 10, "ILE": 8,
    "LEU": 8, "LYS": 9, "MET": 8, "PHE": 11, "PRO": 7,
    "SER": 6, "THR": 7, "TRP": 14, "TYR": 12, "VAL": 7,
}  # fmt: skip

# Three-letter to one-letter residue codes, including the modified residues a
# crystal structure commonly carries. Kept here because BioPython moved
# Polypeptide.three_to_one and the replacement is not obvious: across the runs
# measured, `ImportError: cannot import name 'three_to_one' from
# 'Bio.PDB.Polypeptide'` was the single most repeated sandbox error, and the
# attempts that worked around it produced a chain of 216 literal X's and a
# length that disagreed with the sequence by 125 residues.
_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # Modified residues, mapped to the parent amino acid as the PDB does.
    "MSE": "M", "SEC": "U", "PYL": "O", "HYP": "P", "SEP": "S",
    "TPO": "T", "PTR": "Y", "CSO": "C", "CME": "C", "MLY": "K",
    "KCX": "K", "LLP": "K", "CSD": "C", "OCS": "C", "PCA": "E",
    "ASX": "B", "GLX": "Z", "UNK": "X",
}  # fmt: skip


class Selection(dict):
    """A stored selection: a plain dict with residue-level helpers.

    It *is* the dict ``load_selection`` has always returned (``atoms``,
    ``atom_count``, ``summary`` ...), so existing code is unaffected. The extra
    keys a selection now carries -- ``provenance`` (``"user"`` for residues
    picked by hand, ``"agent"`` otherwise), ``name``, ``parent`` -- are ordinary
    dict entries when present.
    """

    def residues(self) -> list[dict]:
        """The selection's residues, once each, in the order they appear.

        Each residue is a dict with both numbering systems, because they differ
        for many structures:

        - ``number`` / ``chain``: author numbering -- what the viewer and the
          PDB entry show, and what a person means by "residue 56".
        - ``label_seq`` / ``label_chain``: label numbering -- what design tools
          such as RFD4 call ``res_id``.
        - ``name`` (three-letter code), ``ins_code``, ``entity_type``.
        - ``atoms``: names of this residue's atoms that the selection holds.
        - ``partial``: True when only some of a standard residue's atoms are
          selected (a user right-clicked individual atoms, or
          ``select_residues`` was given ``"56:OH"``). A hotspot built from a
          partial residue conditions on those atoms only.

        A selection posted before author ids were recorded has only label ids;
        ``number`` then repeats ``label_seq`` and ``author_known`` is False.
        """
        seen: dict[tuple, dict] = {}
        for atom in self.get("atoms", []):
            residue = atom.get("residue") or {}
            label_chain = residue.get("chainId")
            label_seq = residue.get("seqNumber")
            if label_chain is None:
                continue
            author_known = "authSeqNumber" in residue and "authChainId" in residue
            chain = residue.get("authChainId", label_chain)
            number = residue.get("authSeqNumber", label_seq)
            ins_code = residue.get("insCode", "") or ""
            key = (chain, number, ins_code, residue.get("name"))
            atom_name = atom.get("name")
            if key in seen:
                if atom_name and atom_name not in seen[key]["atoms"]:
                    seen[key]["atoms"].append(atom_name)
                continue
            seen[key] = {
                "chain": chain,
                "number": number,
                "ins_code": ins_code,
                "label_chain": label_chain,
                "label_seq": label_seq,
                "name": residue.get("name", ""),
                "entity_type": residue.get("entityType", ""),
                "author_known": author_known,
                "atoms": [atom_name] if atom_name else [],
            }
        residues = list(seen.values())
        for r in residues:
            expected = _STANDARD_HEAVY_ATOMS.get(str(r["name"]).upper())
            r["partial"] = bool(r["atoms"]) and expected is not None and len(r["atoms"]) < expected
        return residues

    def residue_numbers(self, chain: Optional[str] = None) -> list[int]:
        """Author residue numbers, optionally for one chain (author chain id)."""
        return [
            r["number"]
            for r in self.residues()
            if r["number"] is not None and (chain is None or r["chain"] == chain)
        ]
