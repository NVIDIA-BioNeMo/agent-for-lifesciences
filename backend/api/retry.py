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

"""Backoff for hosted APIs that refuse a request without having looked at it.

A rate limit or an overloaded gateway says nothing about the request, so
surfacing it to the model as a failure is wrong twice over: the model concludes
the tool is broken, and a budgeted tool is charged a call for work never done.
Everything that calls a hosted NIM, and the MSA service, retries through here.

- ``AEVOM_API_MAX_RETRIES``: retries after the first attempt (default 6).
- ``AEVOM_API_RETRY_BASE_S``: the first wait (default 5 s), doubling each time.
- ``AEVOM_API_RETRY_CAP_S``: the longest single wait (default 60 s).

At the defaults that is at most about three minutes of waiting. A server's
Retry-After is honoured when it asks for longer than the schedule, up to the
cap, and every wait is jittered over its upper half so callers refused together
do not return together.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from collections.abc import Awaitable, Callable
from typing import Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# 500 is left out on purpose: from these services it has meant a request the
# model cannot handle, and repeating it only costs time.
RETRYABLE_STATUS = frozenset({429, 502, 503, 504})

DEFAULT_MAX_RETRIES = 6
DEFAULT_RETRY_BASE_S = 5.0
DEFAULT_RETRY_CAP_S = 60.0

# Replaced in tests, so a schedule can be asserted without waiting it out.
_sleep = asyncio.sleep


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return default


def retry_cap() -> float:
    return _env_number("AEVOM_API_RETRY_CAP_S", DEFAULT_RETRY_CAP_S)


def retry_delays() -> list[float]:
    """The nominal wait before each retry: doubling from the base, capped."""
    retries = max(0, int(_env_number("AEVOM_API_MAX_RETRIES", DEFAULT_MAX_RETRIES)))
    base = _env_number("AEVOM_API_RETRY_BASE_S", DEFAULT_RETRY_BASE_S)
    cap = retry_cap()
    return [min(cap, base * 2**attempt) for attempt in range(retries)]


def is_transient_transport_error(exc: Optional[BaseException]) -> bool:
    """A connection that failed before the server could do any work.

    Timeouts are not transient in this sense: a fold that ran out the clock was
    being computed, and starting it again doubles the cost of the same answer.
    """
    import httpx

    return isinstance(exc, httpx.TransportError) and not isinstance(exc, httpx.TimeoutException)


class RetriesExhausted(Exception):
    """Raised with the last error as its cause, after the final attempt."""

    def __init__(self, last: BaseException, attempts: int, seconds: float):
        super().__init__(f"{last} Still refused after {attempts} attempts over {round(seconds)} seconds.")
        self.last = last
        self.attempts = attempts
        self.seconds = seconds


async def with_backoff(
    call: Callable[[], Awaitable[T]],
    *,
    label: str,
    retryable: Callable[[BaseException], bool],
    retry_after: Callable[[BaseException], Optional[float]] = lambda exc: None,
) -> T:
    """``await call()``, retried on the schedule while ``retryable`` says so.

    A non-retryable error propagates unchanged. A retryable one that outlasts
    the schedule raises :class:`RetriesExhausted` from it, so the caller can say
    how long it tried rather than repeating the first refusal.
    """
    delays = retry_delays()
    cap = retry_cap()
    started = time.monotonic()
    for attempt in range(len(delays) + 1):
        try:
            return await call()
        except Exception as exc:
            if not retryable(exc):
                raise
            if attempt == len(delays):
                raise RetriesExhausted(exc, attempt + 1, time.monotonic() - started) from exc
            wait = random.uniform(delays[attempt] / 2, delays[attempt])
            hint = retry_after(exc)
            if hint is not None:
                wait = max(wait, min(hint, cap))
            logger.warning(
                "%s refused (%s); retry %d of %d in %.1f s", label, exc, attempt + 1, len(delays), wait
            )
            await _sleep(wait)
    raise AssertionError("unreachable")
