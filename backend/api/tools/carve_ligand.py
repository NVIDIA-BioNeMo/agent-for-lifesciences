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

"""Cut a bound ligand into posed pieces, so a new scaffold can be built between them.

A scaffold hop is a 3D placement problem: the contacts are positions, and the
reference's pose says where they are. Writing a replacement as a SMILES string
answers it blind -- a fragment written as text carries no position, and the
junction that decides where a group points is not visible in a template. One
measured run transposed a glycosidic bond, keeping every atom and moving every
contact, across every candidate it built.

This tool is the alternative. It cuts the bound ligand on its own bond graph,
keeps each piece's coordinates, and stores the pieces as posed SDFs -- which is
exactly what ``fragment_link`` takes. The edit then happens on the graph, between
real attachment points, with the retained groups pinned where the reference put
them.

The chemistry lives in ``services/rdkit/app/carve.py``.
"""

import logging
import os
from typing import Any

from api.storage import (
    ArtifactNotFoundError,
    InvalidReferenceError,
    MultiRecordError,
    retrieve_molecule,
)

from .base import ContainerTool, DataIOCategory, ToolResult

logger = logging.getLogger(__name__)

# Cutting is milliseconds; this is generous for a large peptide ligand.
REQUEST_TIMEOUT = 120.0

# Pieces stored as refs. Enough for every piece of a drug-sized ligand, which
# carves into four or five; a 400-atom peptide produces dozens and nobody is
# going to re-bridge those by hand.
MAX_STORED_PIECES = 12

# Rows rendered before the list is summarized.
MAX_PIECE_ROWS = 12


class CarveLigandTool(ContainerTool):
    """Cut a bound ligand into fragments that keep the pose it was found in.

    Data Flow:
        Input: a complex reference and the ligand's chain
        Output: one posed SDF reference per piece, plus what each one contacts
    """

    @property
    def name(self) -> str:
        return "carve_ligand"

    @property
    def summary_template(self) -> str:
        return "Carving the bound ligand into posed fragments..."

    @property
    def service_url(self) -> str:
        return os.environ.get("RDKIT_SERVICE_URL", "http://rdkit:8000")

    @property
    def data_io_category(self) -> DataIOCategory:
        """Takes a structure reference, returns fragment references."""
        return DataIOCategory.INPUT_RETRIEVES

    @property
    def is_async(self) -> bool:
        return False

    def get_schema(self) -> dict[str, Any]:
        """Get OpenAI-compatible function schema."""
        return {
            "type": "function",
            "function": {
                "name": "carve_ligand",
                "description": (
                    "Cut a bound ligand into fragments that KEEP THE POSE it was "
                    "found in, and store each as a posed SDF.\n\n"
                    "WHEN TO USE THIS: you have a complex with a ligand in it and "
                    "you want a different molecule that binds the same way -- a "
                    "scaffold hop, a bioisostere, a core replacement. Carve the "
                    "ligand, keep the pieces that make the contacts you need, and "
                    "hand them to fragment_link to build a new scaffold between "
                    "them. The retained groups stay where the reference put them, "
                    "which is the whole point: a replacement written as a SMILES "
                    "string has no position and the junction that aims a group is "
                    "invisible in a template.\n\n"
                    "The cut lands on BRICS bonds where it can, so pieces come "
                    "back as intact functional groups -- a urea, a diol, an aryl "
                    "-- rather than arbitrary atom sets. Pieces too small to be "
                    "worth pinning are absorbed into their neighbour.\n\n"
                    "Pass `contacts` from plip_interactions and each piece comes "
                    "back with the contacts it makes, so you can see which ones "
                    "earn their place.\n\n"
                    "Pass `template_ref` whenever you have the ligand's SDF or "
                    "SMILES. A PDB block carries no bond orders, so without it "
                    "every aromatic ring reads as alternating single bonds."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "structure_ref": {
                            "type": "string",
                            "description": (
                                "The complex holding the ligand, e.g. "
                                "'pdb_abc12345'. PDB or mmCIF."
                            ),
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "ligand_chain": {
                            "type": "string",
                            "description": (
                                "Chain the ligand sits on. Default 'L', which is "
                                "where a co-folded complex puts it."
                            ),
                        },
                        "template_ref": {
                            "type": "string",
                            "description": (
                                "The same ligand as an SDF or SMILES, to restore "
                                "the bond orders a PDB block cannot carry. "
                                "Without it aromatic rings come back saturated."
                            ),
                            "x-aevom-reference": {"data_type": "sdf"},
                        },
                        "contacts": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Interaction keys from plip_interactions on this "
                                "same complex, to attribute to the pieces that "
                                "make them. Needs the coordinates, so pass the "
                                "keys from a call that reported them."
                            ),
                        },
                        "min_heavy_atoms": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 40,
                            "description": (
                                "Pieces below this are absorbed into a neighbour "
                                "rather than reported. Default 3: a lone "
                                "methylene carries no pharmacophore and pinning "
                                "it only constrains the bridge."
                            ),
                        },
                    },
                    "required": ["structure_ref"],
                },
            },
        }

    async def _fetch(self, reference: str, kind: str) -> str:
        """Retrieve a reference as text, or raise with advice."""
        try:
            content = await retrieve_molecule(self._storage, reference)
        except MultiRecordError as exc:
            raise ValueError(str(exc)) from exc
        except InvalidReferenceError as exc:
            raise ValueError(
                f"Invalid {kind} reference: '{reference}'. A reference looks like "
                f"'pdb_abc12345' and comes from the tool that produced it."
            ) from exc
        except ArtifactNotFoundError as exc:
            raise ValueError(
                f"No {kind} found for reference '{reference}'. The data may have "
                f"expired; re-run the tool that produced it."
            ) from exc
        text = content.decode("utf-8", errors="replace")
        if not text.strip():
            raise ValueError(f"The {kind} stored at '{reference}' is empty.")
        return text

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Carve the referenced complex's ligand and store each posed piece.

        Args:
            arguments: 'structure_ref', plus optional 'ligand_chain',
                'template_ref', 'contacts' and 'min_heavy_atoms'.

        Returns:
            ToolResult naming each piece, its reference and what it contacts.
        """
        structure_ref = (arguments.get("structure_ref") or "").strip()
        ligand_chain = (arguments.get("ligand_chain") or "L").strip() or "L"
        template_ref = (arguments.get("template_ref") or "").strip()
        contact_keys = arguments.get("contacts") or []
        min_heavy_atoms = arguments.get("min_heavy_atoms") or 3

        if not structure_ref:
            return ToolResult.error(
                "The 'structure_ref' parameter is required. Pass the complex "
                "holding the ligand you want to carve, e.g. 'pdb_abc12345'."
            )
        if self._storage is None:
            return ToolResult.error(
                "Storage service not available. Cannot retrieve structures."
            )
        if len(ligand_chain) != 1:
            return ToolResult.error(
                f"'ligand_chain' is one character, got '{ligand_chain}'. A PDB "
                f"chain id is a single letter."
            )

        try:
            complex_pdb = await self._fetch(structure_ref, "structure")
            template = ""
            if template_ref:
                template = await self._fetch(template_ref, "template")
        except ValueError as exc:
            return ToolResult.error(str(exc))

        payload: dict[str, Any] = {
            "complex_pdb": complex_pdb,
            "ligand_chain": ligand_chain,
            "min_heavy_atoms": int(min_heavy_atoms),
        }
        if template:
            # The service reads a molblock or a SMILES, so whichever the task
            # gave the caller goes straight through.
            payload["template_smiles"] = template
        if contact_keys:
            payload["contact_keys"] = [str(key) for key in contact_keys]

        try:
            response = await self._call_service(
                endpoint="/carve-ligand",
                method="POST",
                json_data=payload,
                timeout=REQUEST_TIMEOUT,
            )
        except Exception as exc:
            logger.exception("Carving the ligand failed")
            return ToolResult.error(f"Failed to call the RDKit service: {exc}")

        if not response.get("success"):
            return ToolResult.error(
                "Could not carve the ligand: "
                + response.get("error", "Unknown error from the RDKit service")
            )

        return await self._render(response, structure_ref, ligand_chain)

    async def _render(
        self, response: dict[str, Any], structure_ref: str, ligand_chain: str
    ) -> ToolResult:
        """Store each piece and describe what came out."""
        pieces = response.get("pieces") or []
        warnings = response.get("warnings") or []

        stored: list[tuple[dict[str, Any], str]] = []
        for piece in pieces[:MAX_STORED_PIECES]:
            sdf = piece.get("sdf") or ""
            if not sdf:
                continue
            reference = await self._storage.store(
                data_type="sdf",
                content=sdf.encode("utf-8"),
                metadata={
                    "source": "carve_ligand",
                    "from_structure": structure_ref,
                    "ligand_chain": ligand_chain,
                    "piece_index": piece.get("index"),
                    "piece_smiles": piece.get("smiles"),
                    "heavy_atoms": piece.get("heavy_atoms"),
                    "contacts": piece.get("contacts") or [],
                    "centroid": piece.get("centroid"),
                },
                description=f"carved piece: {piece.get('smiles')}",
            )
            stored.append((piece, reference))

        lig_id = response.get("ligand_identifier") or f"chain {ligand_chain}"
        lig_heavy = response.get("ligand_heavy_atoms")
        heavy_str = f" ({lig_heavy} heavy atoms)" if lig_heavy is not None else ""
        lines = [
            f"Carved {lig_id}{heavy_str} into {len(pieces)} piece(s) "
            f"by {response.get('cut_scheme')}, cutting {response.get('bonds_cut')} "
            f"bond(s). Each keeps the coordinates it had in the complex."
        ]
        lines.append("")
        for piece, reference in stored[:MAX_PIECE_ROWS]:
            contacts = piece.get("contacts") or []
            centroid = piece.get("centroid")
            c_str = (
                f" centroid=({centroid[0]:.1f},{centroid[1]:.1f},{centroid[2]:.1f})"
                if isinstance(centroid, list) and len(centroid) == 3
                else ""
            )
            touches = f" -- contacts {', '.join(contacts)}" if contacts else ""
            lines.append(
                f"  {reference}  {piece.get('heavy_atoms')} heavy atoms  "
                f"{piece.get('smiles')}{c_str}{touches}"
            )
        if len(pieces) > len(stored):
            lines.append(f"  ... and {len(pieces) - len(stored)} more, not stored")

        gaps = response.get("contact_piece_gaps") or []
        if gaps:
            ref_by_idx = {piece.get("index"): ref for piece, ref in stored}
            gap_parts = [
                f"{ref_by_idx.get(g['piece_a'], g['piece_a'])} <-> "
                f"{ref_by_idx.get(g['piece_b'], g['piece_b'])}: {g['centroid_distance_A']:.1f} A"
                for g in gaps[:6]
            ]
            lines.append("")
            lines.append("Centroid gaps between contact-bearing pieces: " + "; ".join(gap_parts))

        bearing = response.get("contact_bearing") or []
        if bearing:
            keep = [ref for piece, ref in stored if piece.get("contacts")]
            lines.append("")
            lines.append(
                f"{len(bearing)} piece(s) make contacts and are the ones worth "
                f"pinning: {', '.join(keep)}. Pass those to fragment_link as "
                f"fragment_sdf_refs and let it build a new scaffold between them; "
                f"the pieces that make no contacts are what you are replacing."
            )
            # Every piece here came out of the reference, so a product built
            # from them starts similar to it by construction. On
            # `smdd_003_5MW4_0` fragment_link was given the novelty reference
            # and the task's bounds on all six calls, and the run still
            # submitted a molecule at Tanimoto 0.553 against a 0.5 ceiling --
            # having cleared the interaction gate at 0.833. The gates had
            # screened the *assembled* candidates; the molecule that was
            # submitted had been edited afterwards and never re-checked.
            lines.append(
                "These pieces are cut from the reference, so anything built "
                "from them resembles it by construction. Pass "
                "`novelty_reference_ref` to fragment_link with the reference "
                "ligand and the task's bounds -- and then check the molecule "
                "you actually submit with `molecule_gates`, because the gates "
                "screened what fragment_link assembled, not whatever you edited "
                "afterwards. One run cleared the interaction gate at 0.833 and "
                "lost the task at Tanimoto 0.553 exactly there."
            )
        elif stored:
            lines.append("")
            lines.append(
                "No contacts were supplied, so nothing is marked as worth "
                "pinning. Run plip_interactions on this same complex and pass its "
                "contacts here to see which pieces earn their place."
            )

        unattributed = response.get("unattributed_contacts") or []
        if unattributed:
            lines.append("")
            lines.append(
                f"{len(unattributed)} contact(s) could not be placed on any "
                f"piece: {', '.join(unattributed)}. They are made by an atom this "
                f"carve did not keep, or by a different ligand in the structure."
            )

        for warning in warnings:
            lines.append("")
            lines.append(f"Note: {warning}")

        import json as _json

        pieces_meta = [
            {
                "ref": reference,
                "index": piece.get("index"),
                "smiles": piece.get("smiles"),
                "heavy_atoms": piece.get("heavy_atoms"),
                "contacts": piece.get("contacts") or [],
                "centroid": piece.get("centroid"),
            }
            for piece, reference in stored
        ]
        pieces_json_ref = await self._storage.store(
            data_type="json",
            content=_json.dumps(
                {
                    "structure_ref": structure_ref,
                    "ligand_chain": ligand_chain,
                    "ligand_identifier": lig_id,
                    "ligand_smiles": response.get("ligand_smiles"),
                    "ligand_heavy_atoms": response.get("ligand_heavy_atoms"),
                    "cut_scheme": response.get("cut_scheme"),
                    "bonds_cut": response.get("bonds_cut"),
                    "pieces": pieces_meta,
                    "contact_piece_gaps": gaps,
                    "unattributed_contacts": unattributed,
                    "warnings": warnings,
                },
                indent=2,
            ).encode("utf-8"),
            metadata={
                "source": "carve_ligand",
                "from_structure": structure_ref,
                "ligand_chain": ligand_chain,
            },
            description=f"Carved pieces and 3D centroids for {lig_id}",
        )
        lines.append("")
        lines.append(
            f"Structured piece geometry and centroids stored as '{pieces_json_ref}' "
            f"(load in python_execute with aevom.load_json('{pieces_json_ref}') or "
            f"aevom.load('{pieces_json_ref}'))."
        )

        metadata = {
            "cut_scheme": response.get("cut_scheme"),
            "bonds_cut": response.get("bonds_cut"),
            "ligand_identifier": lig_id,
            "ligand_smiles": response.get("ligand_smiles"),
            "ligand_heavy_atoms": response.get("ligand_heavy_atoms"),
            "piece_refs": [reference for _, reference in stored],
            "contact_bearing_refs": [
                reference for piece, reference in stored if piece.get("contacts")
            ],
            "contact_piece_gaps": gaps,
            "pieces": pieces_meta,
            "pieces_json_ref": pieces_json_ref,
            "outputs": {"pieces_json": pieces_json_ref},
            "warnings": warnings,
        }

        return ToolResult.text("\n".join(lines), metadata=metadata)
