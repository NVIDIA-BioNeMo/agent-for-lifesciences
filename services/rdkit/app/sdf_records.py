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

"""Index the records of a multi-record SDF.

The backend never parses chemistry, so this is where an SDF's records are
found. It answers two questions per record: where its bytes are, so the
backend can hand a tool exactly that record's original text, and what it is,
so the agent can choose one by name, SMILES or InChIKey.

Boundaries come from RDKit's own ``SDMolSupplier`` rather than a split on
``$$$$``: the supplier is what every downstream consumer parses with, so a
record boundary here is a boundary there. The text is decoded as Latin-1 for
this step because that maps each byte to exactly one character, which makes
character offsets byte offsets; real SD files carry Latin-1 in their data
fields, and a UTF-8 decode would shift every offset after the first one.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import Optional

from rdkit import Chem, RDLogger

logger = logging.getLogger(__name__)

# A bound on one request's work, not a statement about chemistry: describing a
# record costs a parse, a sanitize and an InChI, and a library past this size
# belongs in a batch pipeline rather than an interactive upload.
MAX_RECORDS = 100_000

# SD fields that commonly carry a compound's identifier, in the order a title
# line is most often replaced by one.
_NAME_FIELDS = ("ID", "Name", "NAME", "name", "Title", "Compound", "COMPOUND_ID", "idnumber")

# A z coordinate this close to zero is a 2D depiction, not a conformer.
_FLAT_Z = 1e-4


class SdfRecordsError(ValueError):
    """The payload cannot be indexed at all (as opposed to one bad record)."""


class SdfTooLargeError(SdfRecordsError):
    """More records than one request may index."""


@dataclass
class SdfRecord:
    """One record: where it is and what it holds."""

    record: int
    byte_start: int
    byte_end: int
    name: str
    smiles: Optional[str] = None
    inchikey: Optional[str] = None
    num_heavy_atoms: Optional[int] = None
    num_fragments: Optional[int] = None
    has_3d: bool = False
    error: Optional[str] = None
    properties: dict[str, str] = field(default_factory=dict)


@dataclass
class SdfIndex:
    num_records: int
    kind: str
    records: list[SdfRecord]


def _boundaries(text: str) -> list[tuple[int, int]]:
    """Each record's [start, end) offsets, as the supplier splits them."""
    supplier = Chem.SDMolSupplier()
    supplier.SetData(text, sanitize=False, removeHs=False)
    count = len(supplier)
    if count > MAX_RECORDS:
        raise SdfTooLargeError(
            f"The file holds {count} records, over the {MAX_RECORDS} record limit."
        )

    spans: list[tuple[int, int]] = []
    cursor = 0
    for index in range(count):
        item = supplier.GetItemText(index)
        start = text.find(item, cursor)
        if start < 0:
            raise SdfRecordsError(f"Record {index + 1} could not be located in the file.")
        if text[cursor:start].strip():
            raise SdfRecordsError(
                f"Unexpected content before record {index + 1}; the file is not a plain SDF."
            )
        spans.append((start, start + len(item)))
        cursor = start + len(item)
    if text[cursor:].strip():
        raise SdfRecordsError("Unexpected content after the last record.")
    return spans


def _name(mol: Optional[Chem.Mol], record_text: str, record: int) -> str:
    if mol is not None:
        title = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        if title:
            return title
        for key in _NAME_FIELDS:
            if mol.HasProp(key) and mol.GetProp(key).strip():
                return mol.GetProp(key).strip()
    else:
        first_line = record_text.split("\n", 1)[0].strip()
        if first_line:
            return first_line
    return f"record {record}"


def _has_3d(mol: Chem.Mol) -> bool:
    if mol.GetNumConformers() == 0:
        return False
    positions = mol.GetConformer().GetPositions()
    return bool(len(positions)) and bool((abs(positions[:, 2]) > _FLAT_Z).any())


def _describe(record: int, span: tuple[int, int], data: bytes) -> SdfRecord:
    raw = data[span[0] : span[1]]
    record_text = raw.decode("utf-8", errors="replace")
    entry = SdfRecord(record=record, byte_start=span[0], byte_end=span[1], name="")

    # ForwardSDMolSupplier rather than MolFromMolBlock: only the supplier reads
    # the SD data fields, and those are often the record's name and its assay
    # values.
    supplier = Chem.ForwardSDMolSupplier(
        io.BytesIO(record_text.encode("utf-8")), sanitize=False, removeHs=False
    )
    mol = next(iter(supplier), None)
    entry.name = _name(mol, record_text, record)
    if mol is None:
        entry.error = "Could not parse this record."
        return entry

    entry.properties = {key: mol.GetProp(key) for key in mol.GetPropNames()}
    entry.has_3d = _has_3d(mol)

    sanitized = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(sanitized)
    except Exception as exc:  # RDKit raises several unrelated types here
        entry.error = f"Sanitization failed: {exc}"
        return entry

    # Hydrogens are kept on read so 3D detection sees the real conformer, but a
    # SMILES that spells them out ("[H]OC([H])...") is not what any scoring tool
    # or reader expects.
    entry.smiles = Chem.MolToSmiles(Chem.RemoveHs(sanitized))
    entry.inchikey = Chem.MolToInchiKey(sanitized) or None
    entry.num_heavy_atoms = sanitized.GetNumHeavyAtoms()
    entry.num_fragments = len(Chem.GetMolFrags(sanitized))
    return entry


def _kind(records: list[SdfRecord]) -> str:
    keys = {entry.inchikey for entry in records if entry.inchikey}
    valid = sum(1 for entry in records if entry.inchikey)
    return "ensemble" if len(records) > 1 and valid > 1 and len(keys) == 1 else "library"


def index_sdf(data: bytes) -> SdfIndex:
    """Find and describe every record in an SDF payload.

    A record that fails to parse or sanitize keeps its place and its number,
    with ``error`` set: renumbering would make every later record reference
    point at a different molecule than the manifest says.
    """
    text = data.decode("latin-1")
    lg = RDLogger.logger()
    lg.setLevel(RDLogger.CRITICAL)
    try:
        spans = _boundaries(text)
        records = [_describe(index + 1, span, data) for index, span in enumerate(spans)]
    finally:
        lg.setLevel(RDLogger.WARNING)
    return SdfIndex(num_records=len(records), kind=_kind(records), records=records)
