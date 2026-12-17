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

"""Serialize the coroutines that share one AsyncSession.

A chat request holds one AsyncSession for its storage and job tracking, and
LangGraph runs the tool calls of one step concurrently. AsyncSession is not
safe for concurrent use: nine dock_library calls in one step each created their
job row at the same instant, and eight failed with "Session is already
flushing" before docking anything.

A session per tool call would avoid the sharing but hold a pooled connection
for each call's whole duration -- minutes, for a dock -- so instead every
repository operation on a session takes that session's lock. The operations
are milliseconds long; the tool work between them still runs in parallel.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import weakref
from typing import Any, Optional


class ReentrantSessionLock:
    """An asyncio lock the holding task may take again.

    Repository methods call one another (``delete`` calls ``get``); a plain
    asyncio.Lock would deadlock the task against itself.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._owner: Optional[asyncio.Task] = None
        self._depth = 0

    async def __aenter__(self) -> "ReentrantSessionLock":
        task = asyncio.current_task()
        if task is not None and self._owner is task:
            self._depth += 1
            return self
        await self._lock.acquire()
        self._owner = task
        self._depth = 1
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self._depth -= 1
        if self._depth == 0:
            self._owner = None
            self._lock.release()


_locks: "weakref.WeakKeyDictionary[Any, ReentrantSessionLock]" = weakref.WeakKeyDictionary()


def session_lock(session: Any) -> ReentrantSessionLock:
    """The lock guarding ``session``, created on first use."""
    lock = _locks.get(session)
    if lock is None:
        lock = _locks[session] = ReentrantSessionLock()
    return lock


def serialized_on_session(cls: type) -> type:
    """Make every public async method of ``cls`` hold ``self._session``'s lock.

    For classes that own an AsyncSession as ``_session``. The whole method is
    guarded, not only its flush: a ``Session.add`` from one coroutine landing
    while another's flush is suspended is as unsafe as two flushes.
    """
    for name, method in list(vars(cls).items()):
        if name.startswith("_") or not inspect.iscoroutinefunction(method):
            continue
        setattr(cls, name, _guarded(method))
    return cls


def _guarded(method: Any) -> Any:
    @functools.wraps(method)
    async def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        async with session_lock(self._session):
            return await method(self, *args, **kwargs)

    return guarded
