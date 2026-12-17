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

"""Save an artifact to the user's machine, through their browser.

``GET /api/storage/artifact/{ref}/file`` is what the storage strip's download
button and the ``download_to_browser`` tool both point the browser at. It is
the only way a file leaves Aevom for the user's disk: the agent never writes
anywhere, it only asks the browser to fetch from here.

Not behind AEVOM_FEAT_STORAGE_ACCESS_API, for the reason the job file route is
not: it is core UI, and it is narrow. It serves only the caller's own session,
and only artifacts on the allowlist in :mod:`api.storage.downloads` -- portable
scientific formats, never arbitrary text or Aevom's internal JSON. The gated
``/download`` and content endpoints in ``api.main`` stay as they are.
"""

from __future__ import annotations

from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response

from api.auth.deps import get_scoped_storage
from api.storage import ArtifactNotFoundError, InvalidReferenceError, SessionScopedStorage
from api.storage.downloads import (
    NotDownloadableError,
    fasta_header,
    fasta_wrap,
    resolve_download,
)
from api.storage.http import stream_artifact
from api.storage.service import ArtifactTooLargeForMemoryError

router = APIRouter(prefix="/api/storage", tags=["downloads"])


def _disposition(filename: str) -> str:
    # download_filename leaves only [A-Za-z0-9._-], so the quoted form is safe.
    return f'attachment; filename="{filename}"'


@router.get("/artifact/{reference}/file")
async def download_artifact_file(
    reference: str,
    filename: Annotated[Optional[str], Query(max_length=200)] = None,
    storage: SessionScopedStorage = Depends(get_scoped_storage),
    range_header: Annotated[Optional[str], Header(alias="Range")] = None,
):
    """One artifact as a file named for what it is, e.g. ``EGFR_pdb_ab12cd34.pdb``.

    Args:
        reference: The artifact, or one record of an SDF (``sdf_x:7``).
        filename: Optional label for the file; sanitised, and given the
            artifact's reference and extension.

    Returns 404 for a missing artifact or another session's, and 415 for one
    whose format is not downloadable.
    """
    try:
        resolved = await resolve_download(storage, reference, stem=filename)
    except (ArtifactNotFoundError, InvalidReferenceError):
        raise HTTPException(status_code=404, detail=f"Artifact not found: {reference}")
    except NotDownloadableError as exc:
        raise HTTPException(status_code=415, detail=str(exc))

    headers = {"Content-Disposition": _disposition(resolved.filename)}

    if resolved.format.wrap_fasta:
        try:
            content = await storage.retrieve(reference)
        except ArtifactTooLargeForMemoryError as exc:
            raise HTTPException(status_code=413, detail=str(exc))
        header = fasta_header(reference, resolved.description, resolved.metadata)
        return Response(
            content=fasta_wrap(content, header),
            media_type=resolved.format.mime,
            headers=headers,
        )

    return await stream_artifact(
        storage,
        reference,
        range_header,
        extra_headers=headers,
        media_type=resolved.format.mime,
    )
