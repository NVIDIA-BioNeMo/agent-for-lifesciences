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

"""A session's artifacts as a zip archive, streamed rather than built in memory.

zipfile writes to a non-seekable stream using data descriptors, so the archive
goes out piece by piece: blob-backed artifacts (trajectories) are copied from
the store chunk by chunk, and nothing near their size is ever held at once.
Binary types are written as their bytes, not base64.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable, Optional

from .datatypes import is_text_type


@dataclass
class ZipEntry:
    name: str
    data_type: str
    content: Optional[bytes] = None  # small artifacts, read before streaming starts
    storage_uri: Optional[str] = None  # blob-backed ones, streamed from the store
    # Read when the entry is reached, so a long archive holds one entry at a time.
    loader: Optional[Callable[[], Awaitable[bytes]]] = None


async def zip_entries(storage, data_type: Optional[str] = None, limit: int = 100) -> list[ZipEntry]:
    """What to put in the archive. Reads small artifacts now, while the request's DB session is open."""
    entries = []
    for row in await storage.list_for_export(data_type=data_type, limit=limit):
        name = f"{row.id}.{row.data_type}"
        if row.storage_uri:
            entries.append(ZipEntry(name, row.data_type, storage_uri=row.storage_uri))
        else:
            entries.append(ZipEntry(name, row.data_type, content=await storage.retrieve(row.id)))
    return entries


class _Sink(io.RawIOBase):
    """A write-only, non-seekable buffer that zipfile writes into and we drain."""

    def __init__(self):
        self._buffer = bytearray()
        self._position = 0

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        self._buffer += data
        self._position += len(data)
        return len(data)

    def tell(self) -> int:
        return self._position

    def take(self) -> bytes:
        data = bytes(self._buffer)
        self._buffer.clear()
        return data


async def stream_zip(entries: list[ZipEntry], blobs) -> AsyncIterator[bytes]:
    sink = _Sink()
    with zipfile.ZipFile(sink, "w") as archive:
        for entry in entries:
            info = zipfile.ZipInfo(entry.name)
            info.compress_type = zipfile.ZIP_DEFLATED if is_text_type(entry.data_type) else zipfile.ZIP_STORED
            with archive.open(info, "w", force_zip64=True) as member:
                if entry.storage_uri:
                    if blobs is None:
                        continue
                    async for chunk in blobs.open(entry.storage_uri):
                        member.write(chunk)
                        yield sink.take()
                elif entry.loader is not None:
                    member.write(await entry.loader())
                else:
                    member.write(entry.content or b"")
            yield sink.take()
    yield sink.take()
