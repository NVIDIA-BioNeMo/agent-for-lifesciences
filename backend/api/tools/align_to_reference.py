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

"""Putting a candidate pose in a reference's frame, and showing the result.

``plip_interactions`` with a reference says *which* contacts a candidate failed
to reproduce. It cannot say whether the candidate came close, and that is where
the next edit comes from: a group two angstroms short of a reference contact
needs a longer linker, while one pointing into a different subpocket needs a
different scaffold. Those are opposite edits, and a list of missing keys does not
tell them apart.

The obstruction is that two co-folds do not share a coordinate frame. Boltz
places the complex wherever it likes, so a candidate's coordinates mean nothing
against a reference's until the receptors are superposed -- which is why reading
displacement off two separate structures is not something a model can do by
inspection, and why this exists as a tool.

The overlay is emitted as a visualization automatically rather than offered as
an option. A reference ligand and a candidate in one pocket, coloured apart, is
the one picture that makes a placement problem look like a placement problem;
leaving it behind a flag means it gets skipped exactly when it is needed.
"""

import logging
import os
from typing import Any

from api.storage import ArtifactNotFoundError, InvalidReferenceError

from .base import ContainerTool, DataIOCategory, ToolResult

logger = logging.getLogger(__name__)

# How many displacement rows to print. A reference fingerprint is small -- across
# the 52 SMDD-Bench scaffold-hopping targets the median is eight contacts and the
# largest eighteen -- so this prints all of them in practice.
MAX_DISPLACEMENT_ROWS = 30

# The chains the service writes the two ligands onto.
REFERENCE_LIGAND_CHAIN = "R"
CANDIDATE_LIGAND_CHAIN = "L"


class AlignToReferenceTool(ContainerTool):
    """Superpose a candidate complex on a reference and measure the difference.

    Data Flow:
        Input: two protein-ligand complex references
        Output: the overlay as a stored PDB, shown automatically, plus a
            displacement per reference contact
    """

    @property
    def name(self) -> str:
        return "align_to_reference"

    @property
    def summary_template(self) -> str:
        return "Aligning the candidate onto the reference..."

    @property
    def service_url(self) -> str:
        return os.environ.get("PLIP_SERVICE_URL", "http://plip:8000")

    @property
    def data_io_category(self) -> DataIOCategory:
        """Retrieves two structures and stores the overlay."""
        return DataIOCategory.BOTH

    @property
    def is_async(self) -> bool:
        return False

    def get_schema(self) -> dict[str, Any]:
        """Get OpenAI-compatible function schema."""
        return {
            "type": "function",
            "function": {
                "name": "align_to_reference",
                "description": (
                    "Superpose a candidate protein-ligand complex onto a "
                    "reference one over their shared pocket, and report how far "
                    "the candidate's atoms are from where the reference made "
                    "each of its contacts.\n\n"
                    "WHEN TO USE THIS: after `plip_interactions` tells you which "
                    "reference contacts a candidate missed. That says WHICH "
                    "contacts are absent; this says HOW FAR each one was from "
                    "landing, which is what decides the next edit. A contact "
                    "two angstroms short needs a longer linker or a bigger "
                    "group; one in a different subpocket needs a different "
                    "scaffold. Those are opposite changes and the missing-key "
                    "list does not distinguish them.\n\n"
                    "YOU CANNOT DO THIS BY INSPECTION. Two co-folds do not "
                    "share a coordinate frame -- the same binding mode comes "
                    "out at different absolute coordinates every time -- so "
                    "comparing coordinates from two structures without "
                    "superposing them first is meaningless.\n\n"
                    "Pass `contact_points` from the `contact_points` field of a "
                    "`plip_interactions` call on the REFERENCE, and each one "
                    "gets a distance to the candidate's nearest atom. Without "
                    "them you still get the overlay and the pocket RMSD, but no "
                    "per-contact numbers.\n\n"
                    "The overlay is shown in the viewer automatically: the "
                    "reference pocket and reference ligand in neutral grey, "
                    "your candidate in green. It is also stored as a PDB you "
                    "can pass to `plip_interactions` -- the two ligands are on "
                    f"chains {REFERENCE_LIGAND_CHAIN} and "
                    f"{CANDIDATE_LIGAND_CHAIN}.\n\n"
                    "Both structures must contain the protein and the ligand, "
                    "and must be the same target numbered the same way. "
                    "Accepts PDB and mmCIF directly."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "candidate_ref": {
                            "type": "string",
                            "description": (
                                "The complex to move: your candidate's co-fold "
                                "or docked pose, e.g. 'mmcif_abc12345'."
                            ),
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "reference_ref": {
                            "type": "string",
                            "description": (
                                "The complex whose frame everything is reported "
                                "in: the molecule whose binding mode you are "
                                "trying to reproduce, as a co-crystal or its "
                                "own co-fold."
                            ),
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "contact_points": {
                            "type": "object",
                            "additionalProperties": {
                                "type": "array",
                                "items": {"type": "number"},
                            },
                            "description": (
                                "The reference's contact coordinates, keyed by "
                                "interaction key, exactly as the "
                                "`contact_points` field of a "
                                "`plip_interactions` call on the reference "
                                "returns them. Each one is measured against the "
                                "candidate's nearest atom."
                            ),
                        },
                        "candidate_ligand": {
                            "type": "string",
                            "description": (
                                "Optional. Which ligand in the candidate to "
                                "align, as a residue name ('UNL') or full "
                                "identifier ('UNL:L:1'). Defaults to the "
                                "largest non-additive HETATM group."
                            ),
                        },
                        "reference_ligand": {
                            "type": "string",
                            "description": "Optional. The same, for the reference.",
                        },
                        "pocket_radius": {
                            "type": "number",
                            "exclusiveMinimum": 0.0,
                            "maximum": 50.0,
                            "description": (
                                "Distance from the reference ligand within "
                                "which a residue counts as pocket and is "
                                "fitted on. Defaults to 10 A. Fitting on the "
                                "pocket rather than the whole chain is "
                                "deliberate: a loop 40 A away contributes to a "
                                "global fit without being relevant."
                            ),
                        },
                    },
                    "required": ["candidate_ref", "reference_ref"],
                },
            },
        }

    async def _fetch(self, ref: str, role: str) -> str:
        """Retrieve one structure, or raise ValueError with advice."""
        ref = (ref or "").strip()
        if not ref:
            raise ValueError(f"The '{role}' parameter is required.")
        try:
            content = await self._storage.retrieve(ref)
        except InvalidReferenceError:
            raise ValueError(
                f"Invalid {role}: '{ref}'. A reference looks like "
                f"'pdb_abc12345' or 'mmcif_abc12345' and comes from vina_dock, "
                f"boltz2_predict, openfold3_predict or fetch_and_clean_pdb."
            )
        except ArtifactNotFoundError:
            raise ValueError(
                f"No structure found for {role} '{ref}'. The data may have "
                f"expired; re-run the tool that produced it."
            )
        text = content.decode("utf-8", errors="replace")
        if not text.strip():
            raise ValueError(f"The structure stored at '{ref}' is empty.")
        return text

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Superpose the candidate on the reference and report the difference.

        Args:
            arguments: Dict with 'candidate_ref' and 'reference_ref', plus
                optional 'contact_points', ligand designations and
                'pocket_radius'.

        Returns:
            ToolResult referencing the overlay PDB, with the displacements
            rendered and the overlay queued for display.
        """
        if self._storage is None:
            return ToolResult.error(
                "Storage service not available. Cannot retrieve structures."
            )

        try:
            candidate = await self._fetch(
                arguments.get("candidate_ref", ""), "candidate_ref"
            )
            reference = await self._fetch(
                arguments.get("reference_ref", ""), "reference_ref"
            )
        except ValueError as exc:
            return ToolResult.error(str(exc))

        contact_points = arguments.get("contact_points") or {}
        if not isinstance(contact_points, dict):
            return ToolResult.error(
                "'contact_points' must be an object mapping interaction keys to "
                "[x, y, z], as the `contact_points` field of a "
                "`plip_interactions` call returns. Got "
                f"{type(contact_points).__name__}."
            )

        payload: dict[str, Any] = {
            "reference_pdb": reference,
            "candidate_pdb": candidate,
        }
        if contact_points:
            payload["contact_points"] = contact_points
        for name in ("candidate_ligand", "reference_ligand"):
            value = (arguments.get(name) or "").strip()
            if value:
                payload[name] = value
        if arguments.get("pocket_radius") is not None:
            try:
                payload["pocket_radius"] = float(arguments["pocket_radius"])
            except (TypeError, ValueError):
                return ToolResult.error(
                    "'pocket_radius' must be a number in angstroms, got "
                    f"{arguments['pocket_radius']!r}."
                )

        try:
            response = await self._call_service(
                endpoint="/align",
                method="POST",
                json_data=payload,
                timeout=120.0,
            )
        except Exception as exc:
            logger.exception("Alignment failed")
            return ToolResult.error(f"Failed to call the PLIP service: {exc}")

        if not response.get("success"):
            return ToolResult.error(
                "Alignment failed: "
                + response.get("error", "Unknown error from the PLIP service")
            )

        return await self._render(response, arguments)

    async def _render(
        self, response: dict[str, Any], arguments: dict[str, Any]
    ) -> ToolResult:
        """Store the overlay, queue it for display, and report the numbers."""
        overlay = response.get("overlay_pdb") or ""
        if not overlay.strip():
            return ToolResult.error(
                "The alignment produced no overlay structure."
            )

        stored = await self._storage.store("pdb", overlay.encode("utf-8"))

        displacements = response.get("displacements") or []
        rmsd = response.get("rmsd", 0.0)
        matched = response.get("matched_residues", 0)
        shift = response.get("centroid_shift", 0.0)

        lines = [
            f"Superposed on {matched} shared pocket residue(s) to "
            f"{rmsd:.2f} A RMSD. The candidate ligand's centroid sits "
            f"{shift:.2f} A from the reference ligand's.",
        ]

        if displacements:
            reached = response.get("num_reached", 0)
            near = response.get("num_near", 0)
            far = response.get("num_far", 0)
            lines.append("")
            lines.append(
                f"Distance from each reference contact to the candidate's "
                f"nearest atom ({reached} already there, {near} within reach, "
                f"{far} in the wrong place):"
            )
            lines.append("")
            lines.append(
                f"  {'contact':<22}{'gap':>7}  {'nearest':<10}verdict"
            )
            for entry in displacements[:MAX_DISPLACEMENT_ROWS]:
                distance = entry.get("distance")
                gap = f"{distance:.2f} A" if distance is not None else "   --"
                nearest = entry.get("nearest_atom") or "-"
                lines.append(
                    f"  {entry.get('key', ''):<22}{gap:>7}  "
                    f"{nearest:<10}{entry.get('verdict', '')}"
                )
            if len(displacements) > MAX_DISPLACEMENT_ROWS:
                lines.append(
                    f"  ... {len(displacements) - MAX_DISPLACEMENT_ROWS} more"
                )
            lines.append("")
            lines.extend(self._advice(displacements))
        else:
            lines.append("")
            lines.append(
                "No contact points were given, so there are no per-contact "
                "distances. Pass the `contact_points` field from a "
                "`plip_interactions` call on the reference to get them."
            )

        lines.append("")
        lines.append(
            f"Overlay stored as {stored} and shown in the viewer: reference "
            f"pocket and reference ligand in grey, candidate in green. The "
            f"reference ligand is chain {REFERENCE_LIGAND_CHAIN} and the "
            f"candidate is chain {CANDIDATE_LIGAND_CHAIN}."
        )

        for warning in response.get("warnings") or []:
            lines.append("")
            lines.append(f"Note: {warning}")

        receptor_chains = sorted(
            {
                line[21]
                for line in overlay.splitlines()
                if line.startswith("ATOM") and len(line) > 21
            }
        )
        return ToolResult.data_reference(
            reference=stored,
            data_type="pdb",
            message="\n".join(lines),
            metadata={
                "rmsd": rmsd,
                "matched_residues": matched,
                "centroid_shift": shift,
                "displacements": displacements,
                "visualization_events": [
                    {
                        "type": "visualize_pdb",
                        "pdb": overlay,
                        "format": "pdb",
                        "label": "candidate on reference",
                        # Two roles are all the viewer has, and this is the
                        # right split for them: everything that was already
                        # true in grey, the thing under test in green.
                        "roles": {
                            "target": receptor_chains + [REFERENCE_LIGAND_CHAIN],
                            "binder": [CANDIDATE_LIGAND_CHAIN],
                        },
                    }
                ],
            },
        )

    @staticmethod
    def _advice(displacements: list[dict[str, Any]]) -> list[str]:
        """Say which kind of edit the displacement pattern calls for.

        The three verdicts correspond to three different changes, and naming
        them is the point of measuring: without it the number is just a number
        and the next edit is still a guess.
        """
        near = [d for d in displacements if d.get("verdict") == "near"]
        far = [d for d in displacements if d.get("verdict") == "far"]

        lines: list[str] = []
        if near:
            lines.append(
                "Within reach -- a group of the right kind is close but not "
                "close enough, so this is a length or size change on an "
                "existing substituent, not a new scaffold: "
                + ", ".join(d.get("key", "") for d in near[:8])
            )
        if far:
            lines.append(
                "In the wrong place -- nothing of the candidate comes near "
                "these, so no re-posing or substituent tweak will reach them. "
                "They need a group placed there, which means changing what the "
                "scaffold spans: "
                + ", ".join(d.get("key", "") for d in far[:8])
            )
        if not near and not far:
            lines.append(
                "Every reference contact already has a candidate atom beside "
                "it. If `plip_interactions` still scores this low, the atoms "
                "are in the right places and the wrong kinds -- check the "
                "element and the protonation at each one rather than moving "
                "anything."
            )
        return lines
