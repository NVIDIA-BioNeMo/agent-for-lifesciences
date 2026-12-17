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

"""Streaming an artifact over HTTP, with single-range ``Range`` support.

Shared by every route that hands artifact bytes out (job files, the sandbox
data route, the download endpoint), so a 1 GB trajectory is never loaded whole
into an API process and a reader can fetch it in pieces.
"""

from __future__ import annotations

import re
from typing import Optional

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from .datatypes import content_type_for

_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")


def parse_range(header: Optional[str], total: int) -> Optional[tuple[int, int]]:
    """An inclusive (start, end) for a single-range header, None for the whole body.

    Raises 416 for a range that cannot be satisfied. Multi-range requests are
    answered with the whole body, which RFC 9110 allows.
    """
    if not header:
        return None
    match = _RANGE.match(header.strip())
    if not match:
        return None
    first, last = match.groups()
    if first == "" and last == "":
        return None
    if first == "":  # suffix: the last N bytes
        length = int(last)
        if length == 0:
            raise HTTPException(status_code=416, headers={"Content-Range": f"bytes */{total}"})
        return max(0, total - length), total - 1
    start = int(first)
    end = int(last) if last else total - 1
    if start >= total or end < start:
        raise HTTPException(status_code=416, headers={"Content-Range": f"bytes */{total}"})
    return start, min(end, total - 1)


async def stream_artifact(
    storage,
    reference: str,
    range_header: Optional[str] = None,
    extra_headers: Optional[dict] = None,
    media_type: Optional[str] = None,
) -> StreamingResponse:
    """A 200 or 206 response streaming ``reference`` from ``storage`` (session-scoped).

    ``media_type`` overrides the content type the data type implies.
    """
    total, data_type = await storage.stat(reference)
    byte_range = parse_range(range_header, total)
    chunks, _, _ = await storage.open_stream(reference, byte_range=byte_range)
    headers = {"Accept-Ranges": "bytes", **(extra_headers or {})}
    if byte_range is None:
        headers["Content-Length"] = str(total)
        status = 200
    else:
        start, end = byte_range
        headers["Content-Length"] = str(end - start + 1)
        headers["Content-Range"] = f"bytes {start}-{end}/{total}"
        status = 206
    return StreamingResponse(
        chunks, status_code=status, media_type=media_type or content_type_for(data_type), headers=headers
    )
