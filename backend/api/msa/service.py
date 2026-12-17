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

"""One way to get an alignment for a protein sequence.

``msa_search`` and every folding tool call :func:`get_msa`, so they share a
backend, a cache and a failure vocabulary. Configuration is read per call:

- ``AEVOM_MSA_BACKEND``: ``nim`` (default) or ``colabfold``.
- ``AEVOM_COLABFOLD_URL``: the ColabFold server, for the ``colabfold`` backend.
- ``AEVOM_MSA_CACHE_TTL_S``: how long an alignment is reused (default 7 days).
- ``AEVOM_MSA_MAX_CONCURRENCY``: searches in flight per backend (default 1);
  the rest queue.
- ``AEVOM_MSA_CACHE_ONLY``: serve the configured backend from the cache and
  never search it -- for a backend this process cannot reach, whose
  alignments were seeded with :func:`seed_msa_cache` from somewhere that can.
- ``AEVOM_MSA_FALLBACK_BACKEND``: a second backend for when the first gives
  nothing, whether a cache-only miss or a failed search. Unset by default.

A rate-limited search is retried on :mod:`api.retry`'s schedule (at most about
three minutes of waiting) before a chain is folded without an alignment, with
a warning saying so.

The cache is shared across sessions. It is keyed by the sequence, the backend
and its parameters, so a hit returns exactly what a fresh search for the same
sequence would have, and nothing about who asked.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Optional

from api.retry import RetriesExhausted, with_backoff

from .backends import BACKENDS, MsaError, count_sequences

logger = logging.getLogger(__name__)

DEFAULT_BACKEND = "nim"
DEFAULT_CACHE_TTL_S = 7 * 24 * 3600
_CACHE_PREFIX = "aevom:msa:v1:"
_MEMORY_CACHE_SIZE = 256

_memory_cache: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_inflight: dict[str, asyncio.Lock] = {}


@dataclass(frozen=True)
class MsaResult:
    a3m: str
    depth: int
    backend: str
    cached: bool
    db_sequence_counts: dict[str, int] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    # Set when the configured backend gave nothing and the fallback served this.
    fallback_from: Optional[str] = None


def _backend_name(variable: str, default: Optional[str]) -> Optional[str]:
    name = (os.environ.get(variable) or default or "").strip().lower()
    if not name:
        return None
    if name not in BACKENDS:
        raise MsaError(f"{variable}={name!r} is not a known MSA backend; choose from {', '.join(sorted(BACKENDS))}.")
    return name


def msa_backend_name() -> str:
    return _backend_name("AEVOM_MSA_BACKEND", DEFAULT_BACKEND)


def msa_fallback_backend_name() -> Optional[str]:
    name = _backend_name("AEVOM_MSA_FALLBACK_BACKEND", None)
    return None if name == msa_backend_name() else name


def msa_cache_only() -> bool:
    return (os.environ.get("AEVOM_MSA_CACHE_ONLY") or "").strip().lower() in {"1", "true", "yes", "on"}


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return default


def _cache_ttl() -> int:
    return int(_env_number("AEVOM_MSA_CACHE_TTL_S", DEFAULT_CACHE_TTL_S))


DEFAULT_MAX_CONCURRENCY = 1
_limits: dict[tuple[int, str], asyncio.Semaphore] = {}


def _concurrency_limit(backend_name: str) -> asyncio.Semaphore:
    """How many searches this process sends a backend at once.

    Six searches sent to the hosted NIM together finished one at a time and
    the rest were refused with 429; retrying them independently only made them
    collide again. Queueing here turns a refusal into a wait. Keyed by event
    loop, since a semaphore belongs to one.
    """
    key = (id(asyncio.get_running_loop()), backend_name)
    if key not in _limits:
        size = max(1, int(_env_number("AEVOM_MSA_MAX_CONCURRENCY", DEFAULT_MAX_CONCURRENCY)))
        _limits[key] = asyncio.Semaphore(size)
    return _limits[key]


async def _search_with_retries(backend: Any, backend_name: str, sequence: str):
    """``backend.search``, queued per backend and retried through rate limits."""
    async with _concurrency_limit(backend_name):
        return await _retry(backend, backend_name, sequence)


async def _retry(backend: Any, backend_name: str, sequence: str):
    """Retry the search at the head of the queue until it is let through.

    The slot is held while backing off. The hosted NIM's limit is a rate as
    well as a concurrency -- about one search a minute per key, measured -- so
    requests that gave the slot up to wait out a 429 kept losing it to the next
    in line, and the last of six queued searches ran out of retries spent
    behind the other five. Holding it means only the head of the queue spends
    attempts, and those cover only what this process cannot see, such as
    another replica on the same key.
    """
    try:
        return await with_backoff(
            lambda: backend.search(sequence),
            label=f"MSA search on {backend_name}",
            retryable=lambda exc: isinstance(exc, MsaError) and exc.retryable,
            retry_after=lambda exc: getattr(exc, "retry_after", None),
        )
    except RetriesExhausted as exhausted:
        raise MsaError(
            f"{exhausted.last} The {backend_name} MSA service was still refusing "
            f"after {exhausted.attempts} attempts over {round(exhausted.seconds)} seconds.",
            retryable=True,
        ) from exhausted.last


def sequence_from_text(text: str) -> str:
    """A bare sequence from stored text: plain, or the first record of a FASTA."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if lines and lines[0].startswith(">"):
        body: list[str] = []
        for line in lines[1:]:
            if line.startswith(">"):
                break
            body.append(line)
        lines = body
    return "".join("".join(lines).split()).upper()


def _cache_key(backend: str, params: dict[str, Any], sequence: str) -> str:
    material = json.dumps({"backend": backend, "params": params, "sequence": sequence}, sort_keys=True)
    return _CACHE_PREFIX + hashlib.sha256(material.encode("utf-8")).hexdigest()


def _get_redis() -> Optional[Any]:
    """The shared Redis client, or None when this process has none."""
    try:
        from api.redis import get_redis

        return get_redis()
    except (RuntimeError, ImportError):
        return None


async def _cache_get(key: str) -> Optional[dict[str, Any]]:
    if key in _memory_cache:
        _memory_cache.move_to_end(key)
        return _memory_cache[key]
    redis = _get_redis()
    if redis is None:
        return None
    try:
        raw = await redis.get(key)
    except Exception as exc:  # noqa: BLE001 - a cache miss is never an error
        logger.debug("MSA cache read skipped: %s", exc)
        return None
    if not raw:
        return None
    entry = json.loads(raw)
    _remember(key, entry)
    return entry


async def _cache_put(key: str, entry: dict[str, Any], ttl_s: Optional[int] = None) -> None:
    _remember(key, entry)
    redis = _get_redis()
    if redis is None:
        return
    try:
        await redis.set(key, json.dumps(entry), ex=ttl_s or _cache_ttl())
    except Exception as exc:  # noqa: BLE001 - the alignment is still good
        logger.debug("MSA cache write skipped: %s", exc)


def _remember(key: str, entry: dict[str, Any]) -> None:
    _memory_cache[key] = entry
    _memory_cache.move_to_end(key)
    while len(_memory_cache) > _MEMORY_CACHE_SIZE:
        _memory_cache.popitem(last=False)


def clear_memory_cache() -> None:
    _memory_cache.clear()
    _inflight.clear()
    _limits.clear()


async def get_msa(sequence: str) -> MsaResult:
    """An a3m alignment for one protein sequence, from cache or the configured backend.

    Raises:
        MsaError: when no alignment can be produced. Callers decide whether that
            fails the request (``msa_search``) or degrades it to a single-sequence
            fold (the folding tools).
    """
    sequence = sequence_from_text(sequence)
    if not sequence:
        raise MsaError("An MSA needs a protein sequence, and the input was empty.")

    primary = msa_backend_name()
    fallback = msa_fallback_backend_name()
    try:
        return await _from_backend(primary, sequence, search=not msa_cache_only())
    except MsaError as exc:
        if fallback is None:
            raise
        logger.info("MSA from %s unavailable (%s); falling back to %s", primary, exc, fallback)
        result = await _from_backend(fallback, sequence, search=True)
        return replace(result, fallback_from=primary)


async def seed_msa_cache(
    sequence: str, a3m: str, *, backend_name: Optional[str] = None, ttl_s: Optional[int] = None
) -> str:
    """Store an alignment fetched elsewhere, exactly where a search would have.

    Returns the cache key. ``backend_name`` defaults to the configured backend,
    and the key takes that backend's parameters from this process's
    configuration, so a lookup here finds it.
    """
    sequence = sequence_from_text(sequence)
    if not sequence or not a3m.strip():
        raise MsaError("Seeding the MSA cache needs both a sequence and an alignment.")
    name = backend_name or msa_backend_name()
    if name not in BACKENDS:
        raise MsaError(f"{name!r} is not a known MSA backend; choose from {', '.join(sorted(BACKENDS))}.")
    key = _cache_key(name, BACKENDS[name]().params(), sequence)
    await _cache_put(key, {"a3m": a3m, "depth": count_sequences(a3m), "db_sequence_counts": {}}, ttl_s=ttl_s)
    return key


async def _from_backend(backend_name: str, sequence: str, *, search: bool) -> MsaResult:
    backend = BACKENDS[backend_name]()
    params = backend.params()
    key = _cache_key(backend_name, params, sequence)

    # Two chains of a homodimer, or two tools in one turn, ask for the same
    # sequence at once; the second waits for the first's result.
    lock = _inflight.setdefault(key, asyncio.Lock())
    try:
        async with lock:
            return await _search_or_hit(key, backend, backend_name, params, sequence, search=search)
    finally:
        if not lock.locked() and _inflight.get(key) is lock:
            del _inflight[key]


async def _search_or_hit(
    key: str, backend: Any, backend_name: str, params: dict[str, Any], sequence: str, *, search: bool = True
) -> MsaResult:
    entry = await _cache_get(key)
    if entry is not None:
        return MsaResult(
            a3m=entry["a3m"],
            depth=entry["depth"],
            backend=backend_name,
            cached=True,
            db_sequence_counts=entry.get("db_sequence_counts") or {},
            params=params,
        )
    if not search:
        raise MsaError(
            f"No cached {backend_name} alignment for this sequence, and AEVOM_MSA_CACHE_ONLY "
            f"forbids searching {backend_name} from here."
        )

    logger.info("Searching %s for an MSA of a %d-residue sequence", backend_name, len(sequence))
    alignment = await _search_with_retries(backend, backend_name, sequence)
    depth = count_sequences(alignment.a3m)
    await _cache_put(
        key, {"a3m": alignment.a3m, "depth": depth, "db_sequence_counts": alignment.db_sequence_counts}
    )
    return MsaResult(
        a3m=alignment.a3m,
        depth=depth,
        backend=backend_name,
        cached=False,
        db_sequence_counts=alignment.db_sequence_counts,
        params=params,
    )
