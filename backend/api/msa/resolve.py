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

"""What alignment a folding tool gives each protein chain.

Every tool that folds proteins resolves a chain's MSA here, and builds the
schema fields that control it from here, so ``boltz2`` and ``openfold3`` cannot
disagree about what ``msa_ref`` or ``msa`` mean. ``test_msa_contract`` holds any
future folding tool to the same contract.

Precedence, per protein chain: the chain's own ``msa_ref``, then the request's
top-level ``msa_ref`` (first protein chain without one, then spent), then the
request's ``msa`` mode -- ``auto`` searches for an alignment, ``none`` folds from
the single sequence. ``AEVOM_MSA_DEFAULT`` sets the mode when the caller does not.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from weakref import WeakValueDictionary
from dataclasses import dataclass
from typing import Any, Optional

from .backends import LocalMsaNotReady, MsaError
from .service import get_msa

logger = logging.getLogger(__name__)

MSA_MODES = ("auto", "none")
DEFAULT_MSA_MODE = "auto"

# Serialize matching lookups and stores in this process. References remain
# session-scoped even though the underlying search cache is shared.
_artifact_locks: WeakValueDictionary[tuple[str, str], asyncio.Lock] = WeakValueDictionary()


def default_msa_mode() -> str:
    mode = (os.environ.get("AEVOM_MSA_DEFAULT") or DEFAULT_MSA_MODE).strip().lower()
    if mode not in MSA_MODES:
        logger.warning("AEVOM_MSA_DEFAULT=%r is not one of %s; using %s", mode, MSA_MODES, DEFAULT_MSA_MODE)
        return DEFAULT_MSA_MODE
    return mode


def parse_msa_mode(value: Any) -> str:
    if value is None or value == "":
        return default_msa_mode()
    mode = str(value).strip().lower()
    if mode not in MSA_MODES:
        raise ValueError(f"msa must be one of {', '.join(MSA_MODES)}, got {value!r}.")
    return mode


def msa_mode_property() -> dict[str, Any]:
    return {
        "type": "string",
        "enum": list(MSA_MODES),
        "description": (
            "How protein chains without an msa_ref get an alignment. 'auto' searches "
            "sequence databases (cached per sequence; adds up to a minute the first "
            "time a sequence is seen), 'none' folds from the single sequence. "
            f"Default: '{default_msa_mode()}' in this deployment."
        ),
    }


def top_level_msa_ref_property() -> dict[str, Any]:
    return {
        "type": "string",
        "description": (
            "MSA reference from msa_search, applied to the first protein chain "
            "that has no msa_ref of its own. Without one, the msa mode applies."
        ),
        "x-aevom-reference": {"data_type": "msa"},
    }


def chain_msa_ref_property() -> dict[str, Any]:
    return {
        "type": "string",
        "description": (
            "MSA reference from msa_search for this chain. Proteins only. Takes "
            "precedence over the top-level msa_ref and the msa mode."
        ),
        "x-aevom-reference": {"data_type": "msa"},
    }


@dataclass(frozen=True)
class ChainMsa:
    """The alignment a chain was folded with, and where it came from."""

    chain_id: str
    source: str  # "explicit", "auto" or "none"
    a3m: Optional[str] = None
    reference: Optional[str] = None
    backend: Optional[str] = None
    depth: Optional[int] = None
    cached: Optional[bool] = None
    warning: Optional[str] = None
    fallback_from: Optional[str] = None

    def provenance(self) -> dict[str, Any]:
        record: dict[str, Any] = {"chain_id": self.chain_id, "source": self.source}
        for key in ("reference", "backend", "depth", "cached", "warning", "fallback_from"):
            value = getattr(self, key)
            if value is not None:
                record[key] = value
        return record


async def _retrieve_msa(storage: Any, msa_ref: str) -> str:
    from api.storage import ArtifactNotFoundError, InvalidReferenceError

    if storage is None:
        raise ValueError("Storage service not available. Cannot retrieve MSA data.")
    try:
        content = await storage.retrieve(msa_ref)
    except InvalidReferenceError:
        raise ValueError(f"Invalid MSA reference: '{msa_ref}'. Use msa_search first to generate an MSA.")
    except ArtifactNotFoundError:
        raise ValueError(
            f"MSA not found for reference '{msa_ref}'. The data may have expired; "
            "re-run msa_search to get a fresh reference."
        )
    a3m = content.decode("utf-8")
    logger.info("Retrieved MSA from %s (%d chars)", msa_ref, len(a3m))
    return a3m


async def _store_auto_msa(storage: Any, sequence: str, result: Any) -> str:
    """Reuse an identical live session artifact, including older unindexed MSAs."""
    from api.storage import ArtifactNotFoundError

    content = result.a3m.encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    session = getattr(storage, "session_id", None)
    # Unscoped storage is used by tests; production uses SessionScopedStorage.
    key = (session or f"storage:{id(storage)}", digest)
    lock = _artifact_locks.setdefault(key, asyncio.Lock())
    async with lock:
        candidates = await storage.search_artifacts(data_type="msa", limit=None)
        for candidate in candidates:
            known_digest = (candidate.get("metadata") or {}).get("a3m_sha256")
            if known_digest and known_digest != digest:
                continue
            try:
                existing = await storage.retrieve(candidate["reference"])
            except ArtifactNotFoundError:
                continue  # It was deleted after the lookup.
            if existing == content:
                return candidate["reference"]
        return await storage.store(
            data_type="msa",
            content=content,
            metadata={
                "a3m_sha256": digest,
                "query_sequence_length": len(sequence),
                "num_sequences": result.depth,
                "backend": result.backend,
                "search_params": result.params,
                "cached": result.cached,
                "db_sequence_counts": result.db_sequence_counts,
            },
            description="Automatically generated MSA",
        )


async def resolve_chain_msa(
    *,
    chain_id: str,
    sequence: str,
    msa_ref: str,
    mode: str,
    storage: Any,
) -> ChainMsa:
    """The alignment for one protein chain.

    ``msa_ref`` is whichever reference won precedence for this chain, or empty.
    A failed ``auto`` search degrades to a single-sequence fold with a warning
    rather than failing the prediction.

    Raises:
        ValueError: for an explicit reference that does not resolve.
    """
    if msa_ref:
        a3m = await _retrieve_msa(storage, msa_ref)
        depth = sum(1 for line in a3m.splitlines() if line.startswith(">"))
        return ChainMsa(chain_id=chain_id, source="explicit", a3m=a3m, reference=msa_ref, depth=depth)

    if mode == "none":
        return ChainMsa(chain_id=chain_id, source="none")

    try:
        result = await get_msa(sequence)
    except LocalMsaNotReady:
        raise
    except MsaError as exc:
        return _fallback(chain_id, str(exc))
    except Exception as exc:  # noqa: BLE001 - an alignment must never sink the fold
        logger.exception("Automatic MSA failed for chain %s", chain_id)
        return _fallback(chain_id, str(exc) or type(exc).__name__)
    reference = None
    warning = None
    try:
        if storage is None:
            raise RuntimeError("storage is unavailable")
        reference = await _store_auto_msa(storage, sequence, result)
    except Exception:  # noqa: BLE001 - saving an alignment must never sink the fold
        logger.exception("Could not save automatic MSA for chain %s", chain_id)
        warning = (
            f"Chain {chain_id}: the automatic MSA was used for folding but "
            "could not be saved as an artifact."
        )
    return ChainMsa(
        chain_id=chain_id,
        source="auto",
        a3m=result.a3m,
        reference=reference,
        warning=warning,
        backend=result.backend,
        depth=result.depth,
        cached=result.cached,
        fallback_from=result.fallback_from,
    )


def _fallback(chain_id: str, reason: str) -> ChainMsa:
    warning = (
        f"Chain {chain_id}: the automatic MSA search failed ({reason}), so this chain "
        "was folded from its single sequence. Predictions without an alignment are "
        "usually less accurate."
    )
    logger.warning(warning)
    return ChainMsa(chain_id=chain_id, source="none", warning=warning)


def msa_metadata(chains: list[ChainMsa]) -> dict[str, Any]:
    """Storage metadata for the chains' alignments."""
    if not chains:
        return {}
    return {"msa": [chain.provenance() for chain in chains]}


def msa_summary_lines(chains: list[ChainMsa]) -> list[str]:
    """One line per protein chain for the model, plus any warnings."""
    lines = []
    for chain in chains:
        if chain.source == "explicit":
            detail = f"from {chain.reference} ({chain.depth} sequences)"
        elif chain.source == "auto":
            origin = "cached" if chain.cached else "searched"
            detail = f"automatic, {origin} via {chain.backend} ({chain.depth} sequences)"
            if chain.reference:
                detail += f", stored as {chain.reference}"
            if chain.fallback_from:
                detail += f", because {chain.fallback_from} had none for this sequence"
        else:
            detail = "none, folded from the single sequence"
        lines.append(f"- MSA for chain {chain.chain_id}: {detail}")
    lines.extend(f"- Warning: {chain.warning}" for chain in chains if chain.warning)
    return lines
