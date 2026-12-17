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

"""Which artifacts a user may save to their own machine, and as what file.

A download leaves Aevom as a file another program will open, so the bar is a
format with a conventional extension that tools outside Aevom read: SDF, PDB,
mmCIF, FASTA and the like. Plain text, skill documents, numpy arrays and the
JSON schemas only Aevom understands do not clear it, and the download route
refuses them rather than handing out a ``.txt`` nobody can use.

This is the one place that decision is made. The browser download route and
the ``download_to_browser`` tool both resolve through :func:`resolve_download`,
and ``/api/info`` publishes :func:`download_config` so the storage strip only
offers a download button where the route will honour it.

Bytes are served as stored. The only rewrite is giving a bare sequence the
``>`` header that makes it a FASTA file; converting between formats is left to
the tools that already do it, so a download never invents a structure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .datatypes import DataType, resolve


@dataclass(frozen=True)
class DownloadFormat:
    """The file an artifact downloads as.

    Attributes:
        extension: File extension, without the dot.
        mime: Content type sent with the file.
        wrap_fasta: The artifact is a bare sequence and gains a FASTA header.
    """

    extension: str
    mime: str
    wrap_fasta: bool = False


_FASTA_MIME = "text/x-fasta"

_BY_TYPE: dict[DataType, DownloadFormat] = {
    DataType.SDF: DownloadFormat("sdf", "chemical/x-mdl-sdfile"),
    DataType.MOL: DownloadFormat("mol", "chemical/x-mdl-molfile"),
    DataType.MOL2: DownloadFormat("mol2", "chemical/x-mol2"),
    DataType.PDBQT: DownloadFormat("pdbqt", "chemical/x-pdbqt"),
    DataType.SMILES: DownloadFormat("smi", "chemical/x-daylight-smiles"),
    DataType.PDB: DownloadFormat("pdb", "chemical/x-pdb"),
    DataType.MMCIF: DownloadFormat("cif", "chemical/x-mmcif"),
    DataType.CIF: DownloadFormat("cif", "chemical/x-cif"),
    DataType.ANNOTATED_CIF: DownloadFormat("cif", "chemical/x-mmcif"),
    DataType.FASTA: DownloadFormat("fasta", _FASTA_MIME),
    DataType.SEQUENCE: DownloadFormat("fasta", _FASTA_MIME, wrap_fasta=True),
    DataType.DNA: DownloadFormat("fasta", _FASTA_MIME, wrap_fasta=True),
    DataType.RNA: DownloadFormat("fasta", _FASTA_MIME, wrap_fasta=True),
    DataType.MSA: DownloadFormat("a3m", "text/plain"),
    DataType.CSV: DownloadFormat("csv", "text/csv"),
    DataType.JSON: DownloadFormat("json", "application/json"),
    DataType.DCD: DownloadFormat("dcd", "application/octet-stream"),
    DataType.XTC: DownloadFormat("xtc", "application/octet-stream"),
    DataType.MTZ: DownloadFormat("mtz", "application/octet-stream"),
    DataType.CCP4: DownloadFormat("ccp4", "application/octet-stream"),
    DataType.DX: DownloadFormat("dx", "text/plain"),
}

# `text` artifacts that are really a named format, keyed by `metadata.format`.
# The LigandScout pharmacophore export is stored this way by pharmacophore_model.
_TEXT_FORMATS: dict[str, DownloadFormat] = {
    "pml": DownloadFormat("pml", "application/xml"),
}

# An MSA from an MCP tool may be any of the three alignment formats the
# detector recognises; msa_search always stores A3M.
_MSA_FORMATS: tuple[tuple[re.Pattern[bytes], DownloadFormat], ...] = (
    (re.compile(rb"#\s*STOCKHOLM"), DownloadFormat("sto", "text/plain")),
    (re.compile(rb"CLUSTAL"), DownloadFormat("aln", "text/plain")),
)

# How much of an artifact's start :func:`resolve_download` reads to tell
# alignment formats apart.
HEAD_BYTES = 256

FASTA_LINE_WIDTH = 60
MAX_FILENAME_CHARS = 100

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_DOT_RUNS = re.compile(r"\.{2,}")


class NotDownloadableError(Exception):
    """The artifact exists, but is not a format that may be downloaded."""


def needs_head(data_type: str) -> bool:
    """Whether :func:`download_format` needs the artifact's leading bytes."""
    return resolve(data_type) is DataType.MSA


def download_format(
    data_type: str,
    metadata: Optional[Mapping[str, Any]] = None,
    head: bytes = b"",
) -> Optional[DownloadFormat]:
    """The file an artifact downloads as, or None when it may not be downloaded.

    Args:
        data_type: The artifact's storage type.
        metadata: Its metadata; only ``format`` is read, for ``text`` artifacts.
        head: Its first bytes, needed only when :func:`needs_head` says so.
    """
    resolved = resolve(data_type)
    if resolved is DataType.TEXT:
        declared = str((metadata or {}).get("format") or "").strip().lower()
        return _TEXT_FORMATS.get(declared)
    if resolved is DataType.MSA:
        start = head.lstrip()
        for marker, fmt in _MSA_FORMATS:
            if marker.match(start):
                return fmt
    return _BY_TYPE.get(resolved) if resolved else None


def download_config() -> dict[str, Any]:
    """What the browser may offer to download, published via ``/api/info``.

    ``types`` maps a storage type to its extension. ``text_formats`` maps the
    ``metadata.format`` of a ``text`` artifact to its extension; any other
    ``text`` artifact is not downloadable. An MSA is listed under its A3M
    extension, though a Stockholm or Clustal one downloads as ``.sto`` or
    ``.aln``.
    """
    return {
        "types": {dt.value: fmt.extension for dt, fmt in _BY_TYPE.items()},
        "text_formats": {name: fmt.extension for name, fmt in _TEXT_FORMATS.items()},
    }


def describe_allowed() -> str:
    """The allowlist as one sentence, for error messages."""
    types = ", ".join(sorted(dt.value for dt in _BY_TYPE))
    text = ", ".join(f".{fmt.extension}" for fmt in _TEXT_FORMATS.values())
    return f"Downloadable types: {types}; and text artifacts exported as {text}."


def _slug(text: str) -> str:
    return _DOT_RUNS.sub(".", _UNSAFE_FILENAME_CHARS.sub("_", text)).strip("._-")


def download_filename(
    reference: str,
    description: Optional[str],
    metadata: Optional[Mapping[str, Any]],
    fmt: DownloadFormat,
    stem: Optional[str] = None,
) -> str:
    """A safe filename for an artifact: ``<label>_<reference>.<extension>``.

    The label is ``stem`` when given, else the description, else
    ``metadata.name``. Everything outside ``[A-Za-z0-9._-]`` becomes ``_``, so
    the name can neither leave the download directory nor break out of the
    quoted ``Content-Disposition`` value. The reference stays in the name so
    the file can be traced back to the artifact it came from.
    """
    reference_part = _slug(reference.replace(":", "_"))
    label_source = stem or description or (metadata or {}).get("name") or ""
    label = _slug(str(label_source))
    # A caller-chosen stem that already names the reference is not given it twice.
    if stem and reference_part in label:
        base = label
    elif label:
        base = f"{label}_{reference_part}"
    else:
        base = reference_part
    suffix = f".{fmt.extension}"
    base = base[: MAX_FILENAME_CHARS - len(suffix)].rstrip("._-") or reference_part
    return base + suffix


def fasta_header(reference: str, description: Optional[str], metadata: Optional[Mapping[str, Any]]) -> str:
    """The ``>`` line for a sequence that has none: its reference, then what it is."""
    metadata = metadata or {}
    label = description or metadata.get("gene_name") or metadata.get("name") or ""
    label = " ".join(str(label).split())
    return f">{reference} {label}".rstrip()


def fasta_wrap(content: bytes, header: str) -> bytes:
    """A bare sequence as a FASTA record, wrapped at :data:`FASTA_LINE_WIDTH`.

    Content that already starts with ``>`` is FASTA and is returned unchanged.
    """
    text = content.decode("utf-8")
    if text.lstrip().startswith(">"):
        return content
    residues = "".join(text.split())
    lines = [header] + [
        residues[start : start + FASTA_LINE_WIDTH]
        for start in range(0, len(residues), FASTA_LINE_WIDTH)
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


@dataclass(frozen=True)
class ResolvedDownload:
    """An artifact checked against the allowlist, ready to serve."""

    reference: str
    data_type: str
    description: Optional[str]
    metadata: dict[str, Any]
    format: DownloadFormat
    filename: str


async def _head(storage, reference: str) -> bytes:
    size, _ = await storage.stat(reference)
    if size <= 0:
        return b""
    chunks, _, _ = await storage.open_stream(reference, byte_range=(0, min(HEAD_BYTES, size) - 1))
    return b"".join([chunk async for chunk in chunks])


async def resolve_download(storage, reference: str, stem: Optional[str] = None) -> ResolvedDownload:
    """Check that ``reference`` may be downloaded from this session, and as what.

    Args:
        storage: Session-scoped storage; another session's artifact is not found.
        reference: The artifact, or one record of an SDF (``sdf_x:7``).
        stem: Optional label for the filename.

    Raises:
        ArtifactNotFoundError: Missing, expired, or another session's.
        InvalidReferenceError: Not a well-formed reference.
        NotDownloadableError: Exists, but is not on the allowlist.
    """
    described = await storage.describe(reference)
    data_type = described["data_type"]
    metadata = dict(described.get("metadata") or {})
    description = described.get("description")

    head = await _head(storage, reference) if needs_head(data_type) else b""
    fmt = download_format(data_type, metadata, head)
    if fmt is None:
        raise NotDownloadableError(
            f"{reference} is a '{data_type}' artifact, which is not a format that "
            f"can be downloaded. {describe_allowed()}"
        )
    return ResolvedDownload(
        reference=reference,
        data_type=data_type,
        description=description,
        metadata=metadata,
        format=fmt,
        filename=download_filename(reference, description, metadata, fmt, stem),
    )
