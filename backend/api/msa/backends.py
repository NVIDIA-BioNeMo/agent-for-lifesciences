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

"""Where alignments come from.

Two services answer the same question with different databases, so they do not
return the same alignment for the same sequence:

- ``nim``: NVIDIA's hosted ColabFold MSA Search NIM. UniRef30, ColabFold EnvDB
  and PDB70, merged by the service.
- ``colabfold``: the public ColabFold MMseqs2 server. UniRef30 plus the
  environmental set, which is what ``boltz predict --use_msa_server`` uses.
"""

from __future__ import annotations

import asyncio
import io
import hashlib
import logging
import os
import tarfile
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from api.retry import RETRYABLE_STATUS, is_transient_transport_error

logger = logging.getLogger(__name__)


class MsaError(RuntimeError):
    """An alignment could not be produced. The message is meant for the model.

    ``retryable`` marks a failure that says nothing about the sequence -- a rate
    limit or an overloaded gateway -- so the service tries again rather than
    folding without an alignment. ``retry_after`` is the server's own hint, in
    seconds, when it gave one.
    """

    def __init__(self, message: str, *, retryable: bool = False, retry_after: Optional[float] = None):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


class LocalMsaNotReady(ValueError):
    """A selected local MSA service must not silently degrade a fold."""


@dataclass(frozen=True)
class Alignment:
    a3m: str
    db_sequence_counts: dict[str, int] = field(default_factory=dict)


def count_sequences(a3m: str) -> int:
    return sum(1 for line in a3m.splitlines() if line.startswith(">"))


# ---------------------------------------------------------------------------
# NVIDIA hosted ColabFold MSA Search NIM
# ---------------------------------------------------------------------------

MSA_SEARCH_API_URL = "https://health.api.nvidia.com/v1/biology/colabfold/msa-search/predict"
DEFAULT_E_VALUE = 0.0001
DEFAULT_ITERATIONS = 1
DEFAULT_DATABASES = ["all"]
DEFAULT_OUTPUT_FORMAT = "a3m"
DEFAULT_SEARCH_TYPE = "colabfold"

# A deep search over the full database set can run for minutes. The client
# timeout is derived from this by the base class, so the gateway's poll window
# and the client's patience cannot drift apart.
NIM_POLL_SECONDS = 300


def extract_nim_alignment(response_data: dict) -> str:
    """The best a3m in a NIM response: the merged colabfold one, else the first."""
    alignments = response_data.get("alignments", {})

    colabfold = alignments.get(DEFAULT_SEARCH_TYPE, {})
    a3m_entry = colabfold.get(DEFAULT_OUTPUT_FORMAT, {}) if isinstance(colabfold, dict) else {}
    if isinstance(a3m_entry, dict) and a3m_entry.get("alignment"):
        return a3m_entry["alignment"]

    for db_name, db_data in alignments.items():
        if isinstance(db_data, dict):
            a3m_entry = db_data.get(DEFAULT_OUTPUT_FORMAT, {})
            if isinstance(a3m_entry, dict) and a3m_entry.get("alignment"):
                logger.info("Using alignment from database '%s' (colabfold not available)", db_name)
                return a3m_entry["alignment"]

    raise MsaError(
        "MSA Search API returned no alignments. "
        "The sequence may be too short or have no homologs in the databases."
    )


def nim_db_counts(response_data: dict) -> dict[str, int]:
    counts: dict[str, int] = {}
    for db_name, db_data in response_data.get("alignments", {}).items():
        if isinstance(db_data, dict):
            a3m_entry = db_data.get(DEFAULT_OUTPUT_FORMAT, {})
            if isinstance(a3m_entry, dict) and a3m_entry.get("alignment"):
                counts[db_name] = count_sequences(a3m_entry["alignment"])
    return counts


def _nim_client():
    """A request client that shares NvidiaApiTool's plumbing.

    Named ``msa_search`` so a session that registered a self-hosted MSA Search
    NIM is routed to it whichever tool asked for the alignment. Imported lazily:
    the tools package imports this one.
    """
    from api.tools.base import NvidiaApiTool

    class _NimMsaClient(NvidiaApiTool):
        @property
        def name(self) -> str:
            return "msa_search"

        @property
        def api_endpoint(self) -> str:
            return MSA_SEARCH_API_URL

        def get_schema(self) -> dict:
            raise NotImplementedError("internal client, not a tool")

        async def execute(self, arguments: dict[str, Any]):
            raise NotImplementedError("internal client, not a tool")

    return _NimMsaClient()


class NimBackend:
    name = "nim"

    def params(self) -> dict[str, Any]:
        params = {
            "e_value": DEFAULT_E_VALUE,
            "iterations": DEFAULT_ITERATIONS,
            "databases": DEFAULT_DATABASES,
        }
        client = _nim_client()
        url, _, local = client._resolve_endpoint()
        if local:
            from api.nim.overrides import get_endpoint_override
            override = get_endpoint_override(client._session_id, client.name) if client._session_id else None
            # Compose profile settings describe only the managed instance.
            image = ""
            profile = ""
            if override and override.server_id == "local-msa-search":
                image = os.getenv("AEVOM_MSA_LOCAL_IMAGE", "")
                profile = os.getenv("AEVOM_MSA_LOCAL_PROFILE", "")
            identity = "|".join((url, image, profile))
            params["endpoint_profile_hash"] = hashlib.sha256(identity.encode()).hexdigest()
        return params

    async def search(self, sequence: str) -> Alignment:
        from api.tools.base import NvidiaApiError
        from api.nim.autoconnect import local_nims
        from api.nim.overrides import get_endpoint_override

        client = _nim_client()
        session_id = getattr(client, "_session_id", None)
        override = get_endpoint_override(session_id, "msa_search") if session_id else None
        if override and override.server_id == "local-msa-search":
            server = local_nims.servers.get(override.server_id)
            if not server or not server.info or not server.info.ready:
                raise LocalMsaNotReady("Local MSA Search is not ready. Please retry shortly.")

        request_data = {
            "sequence": sequence,
            "e_value": DEFAULT_E_VALUE,
            "iterations": DEFAULT_ITERATIONS,
            "databases": DEFAULT_DATABASES,
            "output_alignment_formats": [DEFAULT_OUTPUT_FORMAT],
        }
        try:
            # The service retries while holding its queue slot; retrying here
            # as well would multiply the waits.
            result = await client._call_nvidia_api(
                request_data, poll_seconds=NIM_POLL_SECONDS, service_name="MSA Search", retry=False
            )
        except NvidiaApiError as exc:
            raise MsaError(
                str(exc),
                retryable=(
                    exc.status_code in RETRYABLE_STATUS
                    or is_transient_transport_error(exc.__cause__)
                ),
                retry_after=getattr(exc, "retry_after", None),
            ) from exc
        return Alignment(a3m=extract_nim_alignment(result), db_sequence_counts=nim_db_counts(result))


# ---------------------------------------------------------------------------
# Public ColabFold MMseqs2 server
# ---------------------------------------------------------------------------

DEFAULT_COLABFOLD_URL = "https://api.colabfold.com"
# Boltz's --use_msa_server runs with use_env=True and use_filter=True, which is
# ColabFold's "env" mode: UniRef30 plus the environmental databases.
COLABFOLD_MODE = "env"
COLABFOLD_A3M_FILES = ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m")
COLABFOLD_TIMEOUT_SECONDS = 900
COLABFOLD_POLL_INTERVAL_SECONDS = 5.0
COLABFOLD_MAX_DOWNLOAD_BYTES = 256 * 1024 * 1024
_PENDING = {"UNKNOWN", "RUNNING", "PENDING"}


def merge_colabfold_a3m(files: dict[str, str]) -> str:
    """Concatenate ColabFold's per-database a3m files, keeping the query once.

    Each file opens with the query record and separates queries with NUL bytes;
    a single-sequence ticket has one query, so the NULs are dropped.
    """
    merged: list[str] = []
    for name in COLABFOLD_A3M_FILES:
        text = files.get(name)
        if not text:
            continue
        lines = [line for line in text.replace("\x00", "").splitlines() if line.strip()]
        if merged and len(lines) >= 2 and lines[0].startswith(">"):
            lines = lines[2:]
        merged.extend(lines)
    if not merged:
        raise MsaError("The ColabFold server returned no alignment for this sequence.")
    return "\n".join(merged) + "\n"


class ColabFoldBackend:
    name = "colabfold"

    def __init__(self, url: Optional[str] = None, *, poll_interval: float = COLABFOLD_POLL_INTERVAL_SECONDS):
        self.url = (url or os.environ.get("AEVOM_COLABFOLD_URL") or DEFAULT_COLABFOLD_URL).rstrip("/")
        self.poll_interval = poll_interval

    def params(self) -> dict[str, Any]:
        return {"url": self.url, "mode": COLABFOLD_MODE}

    async def search(self, sequence: str) -> Alignment:
        import httpx

        deadline = time.monotonic() + COLABFOLD_TIMEOUT_SECONDS
        headers = {"User-Agent": "aevom"}
        try:
            async with httpx.AsyncClient(timeout=60.0, headers=headers) as client:
                ticket = await self._submit(client, sequence, deadline)
                while ticket.get("status") in _PENDING:
                    if time.monotonic() > deadline:
                        raise MsaError(
                            f"The ColabFold server did not finish within {COLABFOLD_TIMEOUT_SECONDS} seconds."
                        )
                    await asyncio.sleep(self.poll_interval)
                    response = await client.get(f"{self.url}/ticket/{ticket['id']}")
                    response.raise_for_status()
                    ticket = response.json()
                status = ticket.get("status")
                if status != "COMPLETE":
                    raise MsaError(f"The ColabFold server reported status {status} for this sequence.")
                response = await client.get(f"{self.url}/result/download/{ticket['id']}")
                response.raise_for_status()
                if len(response.content) > COLABFOLD_MAX_DOWNLOAD_BYTES:
                    raise MsaError("The ColabFold server returned an alignment larger than Aevom accepts.")
                files = self._unpack(response.content)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            from api.tools.base import parse_retry_after

            raise MsaError(
                f"The ColabFold server at {self.url} answered HTTP {status}.",
                retryable=status in RETRYABLE_STATUS,
                retry_after=parse_retry_after(exc.response.headers.get("retry-after")),
            ) from exc
        except httpx.HTTPError as exc:
            raise MsaError(
                f"Could not reach the ColabFold server at {self.url}: {exc}",
                retryable=is_transient_transport_error(exc),
            ) from exc

        a3m = merge_colabfold_a3m(files)
        counts = {name: count_sequences(text) for name, text in files.items() if name in COLABFOLD_A3M_FILES}
        return Alignment(a3m=a3m, db_sequence_counts=counts)

    async def _submit(self, client, sequence: str, deadline: float) -> dict[str, Any]:
        while True:
            response = await client.post(
                f"{self.url}/ticket/msa", data={"q": f">101\n{sequence}\n", "mode": COLABFOLD_MODE}
            )
            response.raise_for_status()
            ticket = response.json()
            status = ticket.get("status")
            if status == "RATELIMIT":
                if time.monotonic() > deadline:
                    raise MsaError("The ColabFold server kept rate-limiting this request.")
                await asyncio.sleep(self.poll_interval)
                continue
            if status == "MAINTENANCE":
                raise MsaError("The ColabFold server is down for maintenance.")
            if status == "ERROR" or "id" not in ticket:
                raise MsaError(f"The ColabFold server rejected the sequence: {ticket}")
            return ticket

    @staticmethod
    def _unpack(payload: bytes) -> dict[str, str]:
        files: dict[str, str] = {}
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            for member in archive.getmembers():
                name = os.path.basename(member.name)
                if name in COLABFOLD_A3M_FILES and member.isfile():
                    handle = archive.extractfile(member)
                    if handle is not None:
                        files[name] = handle.read().decode("utf-8", "replace")
        return files


BACKENDS = {"nim": NimBackend, "colabfold": ColabFoldBackend}
