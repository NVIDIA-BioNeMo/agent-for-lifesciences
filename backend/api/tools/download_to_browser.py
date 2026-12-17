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

"""Hand the user a stored artifact as a file, through their browser.

The agent has no filesystem and gets none here. This tool checks that the
artifact may be downloaded and tells the browser to fetch it, via a
``download_artifact`` viewer event; the browser saves it from
``GET /api/storage/artifact/{ref}/file``, the same route as the storage strip's
download button. Neither the bytes nor the file ever pass through the agent.
"""

from __future__ import annotations

import logging
from typing import Any

from api.storage import ArtifactNotFoundError, InvalidReferenceError
from api.storage.downloads import NotDownloadableError, resolve_download

from .base import BaseTool, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)

MAX_STEM_CHARS = 80


class DownloadToBrowserTool(BaseTool):
    """Send one stored artifact to the user's browser as a file download.

    Data Flow:
        Input: an artifact reference, or one record of an SDF
        Output: a ``download_artifact`` event for the browser; nothing stored
    """

    @property
    def name(self) -> str:
        return "download_to_browser"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.INPUT_RETRIEVES

    @property
    def summary_template(self) -> str:
        return "Sending a file to your browser..."

    def format_summary(self, arguments: dict) -> str:
        ref = arguments.get("artifact_ref")
        if ref:
            return f"Sending {ref} to your browser..."
        return "Sending a file to your browser..."

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "download_to_browser",
                "description": (
                    "Download a stored artifact to the user's computer. Their "
                    "browser saves it as a file named for what it is (e.g. "
                    "'EGFR_kinase_pdb_ab12cd34.pdb'). Use this whenever the user "
                    "asks to download, save, export or get a file of something "
                    "you have stored.\n\n"
                    "Downloadable: molecules (sdf, mol, mol2, pdbqt, smiles), "
                    "structures (pdb, mmcif/cif), sequences and alignments "
                    "(fasta, sequence, msa), tables and data (csv, json), MD "
                    "trajectories (dcd, xtc), and LigandScout pharmacophore "
                    "exports (the pml_ref from pharmacophore_model). Plain text, "
                    "images, SAFE strings, selections and design specs are not.\n\n"
                    "CHOOSING WHAT TO SEND: resolve the request to one reference "
                    "first. For 'the best/highest scoring molecule', use "
                    "best_candidate or query_candidates, or the scores you "
                    "already have; for one molecule inside a multi-record SDF, "
                    "pass 'sdf_x:N'. Say which artifact you chose and why.\n\n"
                    "CHOOSING THE FORMAT: send the artifact in the format it is "
                    "stored in unless the user asked for another. To give them a "
                    "different format, convert first and download the new "
                    "reference: convert_structure for PDB <-> mmCIF, or "
                    "python_execute with RDKit and aevom.store for SDF to "
                    "MOL2/SMILES and the like.\n\n"
                    "One artifact per call; call again for each file. Never "
                    "paste file contents into the chat instead. A sent download "
                    "is offered to the browser, not confirmed as saved."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "artifact_ref": {
                            "type": "string",
                            "description": (
                                "Reference to the artifact to download, e.g. "
                                "'sdf_a1b2c3d4', or 'sdf_a1b2c3d4:3' for its "
                                "third molecule."
                            ),
                        },
                        "filename": {
                            "type": "string",
                            "description": (
                                "Optional short label for the file, e.g. "
                                "'top_docked_pose'. The reference and the "
                                "extension are added for you; omit it to name "
                                "the file after the artifact's description."
                            ),
                        },
                    },
                    "required": ["artifact_ref"],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Check the artifact can be downloaded and ask the browser to save it."""
        reference = (arguments.get("artifact_ref") or "").strip()
        stem = (arguments.get("filename") or "").strip()[:MAX_STEM_CHARS] or None

        if not reference:
            return ToolResult.invalid_arguments(
                "Pass 'artifact_ref', the reference of the artifact to download."
            )
        if self._storage is None:
            return ToolResult.error(
                "Storage service not available, so nothing can be downloaded."
            )

        try:
            resolved = await resolve_download(self._storage, reference, stem=stem)
        except (ArtifactNotFoundError, InvalidReferenceError):
            return ToolResult.invalid_arguments(
                f"No artifact found for '{reference}' in this session. Check "
                "the reference with search_session_history."
            )
        except NotDownloadableError as exc:
            return ToolResult.invalid_arguments(
                f"{exc} Convert it to one of these first (for example with "
                "python_execute and aevom.store), then download the new reference."
            )

        logger.info(
            "Session %s sent %s to the browser as %s",
            self._session_id,
            reference,
            resolved.filename,
        )
        event: dict[str, Any] = {
            "type": "download_artifact",
            "reference": reference,
            "filename": resolved.filename,
        }
        if stem:
            event["stem"] = stem
        return ToolResult.text(
            f"Sent {reference} ({resolved.data_type}) to the user's browser as "
            f"'{resolved.filename}'. The browser saves it; you will not get "
            "confirmation that it was saved, so do not claim that it was.",
            metadata={
                "visualization_events": [event],
                "download_ref": reference,
                "download_filename": resolved.filename,
            },
        )
