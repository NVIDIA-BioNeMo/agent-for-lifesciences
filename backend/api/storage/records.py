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

"""References to one record of a multi-record SDF.

A multi-record SDF is stored once. ``sdf_ab12cd34:7`` names its seventh record
(counted from 1, as chemists and Open Babel count), and the storage service
resolves it to that record's original bytes. Nothing is ever stored under a
record reference, so a record lives exactly as long as its file.

This module has no storage imports so that the service, the tools and the
reference scanners can all share it without an import cycle.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from api.references import RECORD_SEPARATOR, REFERENCE_PATTERN  # noqa: F401  (re-exported)

logger = logging.getLogger(__name__)

# Only SDF has records; a suffix on any other type is a malformed reference.
RECORD_TYPES = ("sdf",)


class MultiRecordError(Exception):
    """A tool that takes one molecule was given a file holding several."""


def is_record_ref(reference: str) -> bool:
    return RECORD_SEPARATOR in (reference or "")


def split_record_ref(reference: str) -> tuple[str, Optional[int]]:
    """``"sdf_ab12cd34:7"`` -> ``("sdf_ab12cd34", 7)``; a plain reference -> ``(ref, None)``.

    Raises:
        ValueError: The suffix is not a positive record number, or the type has
            no records. The storage service reports this as an invalid reference.
    """
    if RECORD_SEPARATOR not in reference:
        return reference, None
    parent, _, suffix = reference.rpartition(RECORD_SEPARATOR)
    if not suffix.isdigit() or int(suffix) < 1:
        raise ValueError(
            f"'{reference}' is not a record reference: the part after "
            f"'{RECORD_SEPARATOR}' must be a record number counted from 1."
        )
    if not any(parent.startswith(f"{kind}_") for kind in RECORD_TYPES):
        raise ValueError(f"'{reference}' names a record, but only SDF files have records.")
    return parent, int(suffix)


def record_ref(parent: str, record: int) -> str:
    return f"{parent}{RECORD_SEPARATOR}{record}"


def multi_record_message(reference: str, num_records: int, manifest_ref: Optional[str]) -> str:
    table = (
        f"; {manifest_ref} lists them by name, SMILES and InChIKey"
        if manifest_ref
        else ""
    )
    return (
        f"{reference} holds {num_records} molecules and this takes one. Pass one "
        f"record as {reference}:N (1-{num_records}){table}."
    )


async def sdf_record_smiles(storage: Any, reference: str) -> tuple[list[tuple[str, str]], list[str]]:
    """SMILES for an SDF's records, as RDKit read them when the file was indexed.

    For tools that score a list of molecules: an SDF (or one record of it) is
    expanded to ``(smiles, record reference)`` pairs. A record RDKit could not
    read has no SMILES and is returned in the second list, described, so the
    caller can report it rather than lose it.
    """
    parent, record = split_record_ref(reference)
    rows = await storage.record_rows(parent)
    if record is not None:
        rows = [row for row in rows if int(row["record"]) == record]
        if not rows:
            raise ValueError(f"{parent} has no record {record}.")

    found: list[tuple[str, str]] = []
    skipped: list[str] = []
    for row in rows:
        ref = row.get("ref") or record_ref(parent, int(row["record"]))
        if row.get("smiles"):
            found.append((row["smiles"], ref))
        else:
            skipped.append(f"{ref} ({row.get('error') or 'no SMILES was read from it'})")
    return found, skipped


async def first_record_note(storage: Any, reference: str) -> Optional[str]:
    """For a viewer shown a whole multi-record SDF: which record is on screen.

    The viewer draws only the first record, so without this the agent would
    describe a library as one molecule. None when there is nothing to say.
    """
    if is_record_ref(reference) or not reference.startswith("sdf_"):
        return None
    try:
        summary = await storage.record_summary(reference)
    except Exception as exc:  # a note is never worth failing a visualization over
        logger.warning(f"Could not count the records of {reference}: {exc}")
        return None
    if summary["num_records"] <= 1:
        return None
    return (
        f"Showing record 1 of {summary['num_records']}; pass {reference}:N "
        f"(1-{summary['num_records']}) to show another."
    )


async def retrieve_molecule(storage: Any, reference: str) -> bytes:
    """Bytes of exactly one molecule, refusing a multi-record SDF.

    Every single-molecule consumer used to read a multi-record file's first
    record and say nothing. Raising here instead tells the agent how to name
    the record it meant.

    Raises:
        MultiRecordError: ``reference`` is an SDF holding more than one record.
    """
    content, _ = await retrieve_molecule_with_metadata(storage, reference)
    return content


async def retrieve_molecule_with_metadata(storage: Any, reference: str) -> tuple[bytes, dict]:
    """As :func:`retrieve_molecule`, with the artifact's metadata."""
    from .service import RecordIndexError, RecordIndexUnavailableError

    content, metadata = await storage.retrieve_with_metadata(reference)
    if is_record_ref(reference) or not reference.startswith("sdf_"):
        return content, metadata
    try:
        summary = await storage.record_summary(reference)
    except (RecordIndexUnavailableError, RecordIndexError) as exc:
        # Only a file known to hold several molecules is refused. Refusing every
        # SDF while the RDKit service is down would stop work that is almost
        # always single-molecule, and an unreadable file is better reported by
        # the tool that tries to read it.
        logger.warning(f"Could not check {reference} for multiple records: {exc}")
        return content, metadata
    if summary["num_records"] > 1:
        raise MultiRecordError(
            multi_record_message(reference, summary["num_records"], summary.get("manifest_ref"))
        )
    return content, metadata
