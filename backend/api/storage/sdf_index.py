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

"""The record index of a multi-record SDF, and the manifest it is kept in.

This image has no RDKit, so where a record starts and ends is the RDKit
service's answer (``POST /sdf-records``), never a split on ``$$$$`` here. The
answer is kept as a CSV artifact beside the file -- the manifest -- which is
both the agent's table of the records and the resolver's index into the file.
"""

from __future__ import annotations

import base64
import csv
import io
import os
import random
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import httpx

from .records import record_ref

_DEFAULT_RDKIT_SERVICE_URL = "http://rdkit:8000"
_IMPORT_TIME_RDKIT_SERVICE_URL = os.environ.get(
    "RDKIT_SERVICE_URL", _DEFAULT_RDKIT_SERVICE_URL
)
RDKIT_SERVICE_URL = _IMPORT_TIME_RDKIT_SERVICE_URL
INDEX_TIMEOUT_S = float(os.environ.get("AEVOM_SDF_INDEX_TIMEOUT_S", 60))


def _resolve_rdkit_urls() -> list[str]:
    """Return normalized RDKit base URLs, splitting comma-separated pools.

    Supports both single-URL deployments (``http://rdkit:8000``) and multi-node
    training pools (``http://node0:8010,http://node1:8010``). Reads the live
    ``RDKIT_SERVICE_URL`` env var unless the module attribute was explicitly
    overridden (e.g. via monkeypatching in tests).
    """
    if RDKIT_SERVICE_URL != _IMPORT_TIME_RDKIT_SERVICE_URL:
        raw = RDKIT_SERVICE_URL
    else:
        raw = os.environ.get("RDKIT_SERVICE_URL", RDKIT_SERVICE_URL)
    urls = [u.strip().rstrip("/") for u in (raw or "").split(",") if u.strip()]
    return urls or [_DEFAULT_RDKIT_SERVICE_URL]

MANIFEST_ROLE = "sdf_record_index"

_FIXED_COLUMNS = (
    "ref",
    "record",
    "name",
    "smiles",
    "inchikey",
    "num_heavy_atoms",
    "num_fragments",
    "has_3d",
    "error",
)
_OFFSET_COLUMNS = ("byte_start", "byte_end")
# SD field columns beyond this are dropped from the table; the record itself
# still carries every field.
MAX_PROPERTY_COLUMNS = 50


class SdfIndexError(Exception):
    """The file is not a readable SDF."""


class SdfIndexUnavailableError(SdfIndexError):
    """The RDKit service could not be asked."""


@dataclass
class SdfIndex:
    num_records: int
    kind: str
    records: list[dict[str, Any]] = field(default_factory=list)


SdfIndexer = Callable[[bytes], Awaitable[SdfIndex]]


async def index_sdf(content: bytes) -> SdfIndex:
    """Ask the RDKit service where each record is and what it holds."""
    urls = _resolve_rdkit_urls()
    if len(urls) > 1:
        urls = list(urls)
        random.shuffle(urls)

    payload = {"sdf_base64": base64.b64encode(content).decode("ascii")}
    last_unavailable: Optional[SdfIndexUnavailableError] = None
    response: Optional[httpx.Response] = None

    async with httpx.AsyncClient(timeout=INDEX_TIMEOUT_S) as client:
        for base_url in urls:
            try:
                candidate = await client.post(
                    f"{base_url}/sdf-records",
                    json=payload,
                )
            except httpx.HTTPError as exc:
                last_unavailable = SdfIndexUnavailableError(
                    f"The RDKit service could not be reached: {exc}"
                )
                last_unavailable.__cause__ = exc
                continue

            # 404/405: an RDKit service older than this endpoint, as during a
            # rollout that updates the backend first. Not the file's fault.
            if candidate.status_code >= 500 or candidate.status_code in (404, 405):
                last_unavailable = SdfIndexUnavailableError(
                    f"The RDKit service failed ({candidate.status_code})."
                )
                continue

            response = candidate
            break

    if response is None:
        assert last_unavailable is not None
        raise last_unavailable

    if response.status_code == 413:
        raise SdfIndexError(response.json().get("detail") or "Too many records to index.")
    if response.status_code != 200:
        raise SdfIndexError(f"The RDKit service rejected the file ({response.status_code}).")

    body = response.json()
    if not body.get("success"):
        raise SdfIndexError(body.get("error") or "The file could not be read as an SDF.")
    return SdfIndex(num_records=body["num_records"], kind=body["kind"], records=body["records"])


def _property_columns(index: SdfIndex) -> list[str]:
    columns: list[str] = []
    taken = set(_FIXED_COLUMNS) | set(_OFFSET_COLUMNS)
    for record in index.records:
        for key in record.get("properties") or {}:
            column = f"sd_{key}" if key in taken else key
            if column not in columns:
                columns.append(column)
            if len(columns) >= MAX_PROPERTY_COLUMNS:
                return columns
    return columns


def manifest_csv(parent_ref: str, index: SdfIndex) -> bytes:
    """The manifest for ``parent_ref``: one row per record, offsets last."""
    properties = _property_columns(index)
    taken = set(_FIXED_COLUMNS) | set(_OFFSET_COLUMNS)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([*_FIXED_COLUMNS, *properties, *_OFFSET_COLUMNS])
    for record in index.records:
        fields = {
            (f"sd_{key}" if key in taken else key): value
            for key, value in (record.get("properties") or {}).items()
        }
        writer.writerow(
            [
                record_ref(parent_ref, record["record"]),
                record["record"],
                record.get("name") or "",
                record.get("smiles") or "",
                record.get("inchikey") or "",
                "" if record.get("num_heavy_atoms") is None else record["num_heavy_atoms"],
                "" if record.get("num_fragments") is None else record["num_fragments"],
                "true" if record.get("has_3d") else "false",
                record.get("error") or "",
                *(fields.get(column, "") for column in properties),
                record["byte_start"],
                record["byte_end"],
            ]
        )
    return buffer.getvalue().encode("utf-8")


def parse_manifest(content: bytes) -> list[dict[str, Any]]:
    """Manifest rows, in record order, with offsets and numbers as ints."""
    rows = []
    for row in csv.DictReader(io.StringIO(content.decode("utf-8"))):
        row["record"] = int(row["record"])
        row["byte_start"] = int(row["byte_start"])
        row["byte_end"] = int(row["byte_end"])
        rows.append(row)
    return rows


class ManifestCache:
    """Parsed manifests by (owning session, manifest reference).

    Artifacts are immutable, so an entry can never go stale; the bound is only
    on memory. Keyed by session as well so a manifest one session indexed is
    never served to another through a forged ``manifest_ref``.
    """

    def __init__(self, maxsize: int = 64):
        self._entries: OrderedDict[tuple[Optional[str], str], list[dict[str, Any]]] = OrderedDict()
        self._maxsize = maxsize

    def get(self, key: tuple[Optional[str], str]) -> Optional[list[dict[str, Any]]]:
        rows = self._entries.get(key)
        if rows is not None:
            self._entries.move_to_end(key)
        return rows

    def put(self, key: tuple[Optional[str], str], rows: list[dict[str, Any]]) -> None:
        self._entries[key] = rows
        self._entries.move_to_end(key)
        while len(self._entries) > self._maxsize:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()


MANIFEST_CACHE = ManifestCache()
