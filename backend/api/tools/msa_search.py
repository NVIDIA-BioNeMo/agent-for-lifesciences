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

"""MSA Search tool.

Searches protein sequence databases and stores a multiple sequence alignment in
a3m format. The search itself is :func:`api.msa.get_msa`, the same one the
folding tools use when they align a chain automatically, so an alignment from
this tool and one a fold fetched on its own come from the same backend and
cache. This tool exists for inspecting an alignment, or for reusing one
explicitly via ``msa_ref``.
"""

import logging
from typing import Any

from api.msa import MsaError, get_msa, sequence_from_text
from api.msa.backends import MSA_SEARCH_API_URL
from api.storage import (
    ArtifactNotFoundError,
    InvalidReferenceError,
    format_storage_message,
)

from .base import DataIOCategory, NvidiaApiError, NvidiaApiTool, ToolResult

logger = logging.getLogger(__name__)

# Every tool that takes an `msa` reference. test_msa_contract checks this
# against the registry, so a new folding tool cannot be left off.
MSA_CONSUMERS = ["boltz2", "openfold3"]


class MSASearchTool(NvidiaApiTool):
    """Search sequence databases and produce a multiple sequence alignment.

    Data Flow:
        Input: a raw ``sequence``, or ``sequence_ref`` naming a stored sequence
            or FASTA
        Output: Stores a3m MSA text, returns reference (e.g., "msa_abc12345")
    """

    @property
    def name(self) -> str:
        return "msa_search"

    @property
    def summary_template(self) -> str:
        return "Searching sequence databases for MSA..."

    def format_summary(self, arguments: dict) -> str:
        sequence_ref = arguments.get("sequence_ref", "")
        if sequence_ref:
            return f"Running MSA search for {sequence_ref}..."
        return "Searching sequence databases for MSA..."

    @property
    def api_endpoint(self) -> str:
        return MSA_SEARCH_API_URL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.BOTH

    @property
    def is_async(self) -> bool:
        return False

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "msa_search",
                "description": (
                    "Search protein sequence databases to generate a Multiple Sequence "
                    "Alignment (MSA) and store it as an 'msa' reference. The artifact "
                    "contains plain-text A3M, not JSON; inspect it with "
                    "python_execute using aevom.load_text(reference).\n\n"
                    "READ THE SKILL: call "
                    'load_skill(skill_id="msa-search-nim") for what an MSA is used '
                    "for, how alignment depth affects prediction quality, and how to "
                    "judge whether an alignment is deep enough to help.\n\n"
                    "You do not need this tool to fold a protein: boltz2 and openfold3 "
                    "fetch an alignment for each protein chain on their own (their "
                    "msa='auto' mode), from the same search and cache. Use it to "
                    "inspect an alignment -- its depth, its hits -- or to pass one "
                    "explicitly as msa_ref to "
                    f"{' or '.join(MSA_CONSUMERS)}.\n\n"
                    "INPUT: a raw 'sequence', or 'sequence_ref' naming a stored "
                    "sequence or FASTA file (the first record is used).\n\n"
                    "SCOPE: one sequence at a time. Paired MSA search for complexes "
                    "and structural template search are not available in Aevom.\n\n"
                    "Note: a new sequence typically takes 30-60 seconds; a sequence "
                    "already searched is answered from cache."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sequence_ref": {
                            "type": "string",
                            "description": (
                                "Reference to a stored sequence (from "
                                "fetch_protein_sequence) or FASTA file."
                            ),
                            "x-aevom-reference": {"data_type": "sequence"},
                        },
                        "sequence": {
                            "type": "string",
                            "description": (
                                "Raw amino acid sequence. Alternative to sequence_ref."
                            ),
                        },
                        "description": {
                            "type": "string",
                            "description": (
                                "Short description for the MSA result "
                                "(e.g., 'GLP1R MSA', 'PGK1 alignment')."
                            ),
                        },
                    },
                },
            },
        }

    async def _resolve_sequence(self, sequence_ref: str) -> tuple[str, dict[str, Any]]:
        """Retrieve an amino acid sequence from storage by reference."""
        if self._storage is None:
            raise ValueError(
                "Storage service not available. Cannot retrieve sequence data."
            )
        try:
            content, metadata = await self._storage.retrieve_with_metadata(
                sequence_ref
            )
        except InvalidReferenceError:
            raise ValueError(
                f"Invalid sequence reference: '{sequence_ref}'. Pass a stored "
                "sequence or FASTA reference, or the raw 'sequence'."
            )
        except ArtifactNotFoundError:
            raise ValueError(
                f"Sequence not found for reference '{sequence_ref}'. "
                "The data may have expired or the reference is invalid."
            )
        sequence = sequence_from_text(content.decode("utf-8"))
        logger.info(f"Retrieved sequence from {sequence_ref} ({len(sequence)} residues)")
        return sequence, metadata or {}

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Execute MSA search for a protein sequence."""
        sequence_ref = arguments.get("sequence_ref", "")
        raw_sequence = arguments.get("sequence", "")
        description = arguments.get("description")

        if not sequence_ref and not raw_sequence:
            return ToolResult.error(
                "Provide 'sequence' (raw amino acids) or 'sequence_ref' (a stored "
                "sequence or FASTA reference)."
            )

        try:
            if sequence_ref:
                sequence, seq_metadata = await self._resolve_sequence(sequence_ref)
            else:
                sequence, seq_metadata = sequence_from_text(raw_sequence), {}
            if not sequence:
                return ToolResult.error("The sequence is empty.")

            result = await get_msa(sequence)

            logger.info(
                f"MSA search complete: {result.depth} sequences, "
                f"{len(result.a3m)} characters"
            )

            if self._storage is None:
                return ToolResult.error(
                    "Storage service not available. Cannot store MSA data."
                )

            storage_metadata = {
                "query_sequence_length": len(sequence),
                "num_sequences": result.depth,
                "query_only": result.depth <= 1,
                "backend": result.backend,
                "search_params": result.params,
                "cached": result.cached,
                "db_sequence_counts": result.db_sequence_counts,
            }
            if seq_metadata.get("gene_name"):
                storage_metadata["gene_name"] = seq_metadata["gene_name"]

            if not description and seq_metadata.get("gene_name"):
                description = f"{seq_metadata['gene_name']} MSA"

            reference = await self._storage.store(
                data_type="msa",
                content=result.a3m.encode("utf-8"),
                metadata=storage_metadata,
                description=description,
            )

            logger.info(f"Stored MSA as {reference}")

            source_desc = description or seq_metadata.get("gene_name", "protein")
            message = format_storage_message(
                data_type="msa",
                reference=reference,
                source_description=source_desc,
                accepting_tools=MSA_CONSUMERS,
            )
            message += (
                f"\n\nThe MSA is plain-text A3M. To inspect it with "
                f"python_execute, use aevom.load_text('{reference}')."
                f"\n\nMSA statistics:\n"
                f"- Sequences found: {result.depth}\n"
                f"- Query length: {len(sequence)} residues\n"
                f"- Searched with: {result.backend}"
                f"{' (from cache)' if result.cached else ''}"
            )

            if result.depth <= 1:
                message += "\nWarning: query-only alignment; no homolog information is available. This is not evidence of evolutionary support."
            return ToolResult.data_reference(
                reference=reference,
                data_type="msa",
                message=message,
                metadata=storage_metadata,
            )

        except ValueError as e:
            logger.error(f"MSA search validation error: {e}")
            return ToolResult.error(str(e))
        except (MsaError, NvidiaApiError) as e:
            logger.error(f"MSA Search API error: {e}")
            return ToolResult.error(str(e))
        except Exception as e:
            logger.exception("Failed to run MSA search")
            return ToolResult.error(f"Failed to run MSA search: {str(e)}")
