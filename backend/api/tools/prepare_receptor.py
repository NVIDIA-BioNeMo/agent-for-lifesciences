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

"""A docking receptor with exactly the waters, cofactors and metals named.

``vina_dock(remove_water=false)`` keeps every water in the file it is given, so
choosing which waters to dock with has to happen before it, here. The same step
strips a holo structure's ligand: a structure uploaded or co-folded with its
ligand still in the pocket otherwise docks into the ligand's shadow.
"""

import logging
from typing import Any

from api.storage import ArtifactNotFoundError, InvalidReferenceError

from .base import BaseTool, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)


class PrepareReceptorTool(BaseTool):
    """Keep the protein and the named residues; remove everything else.

    Data Flow:
        Input: a structure reference and residue labels
        Output: a receptor pdb reference
    """

    @property
    def name(self) -> str:
        return "prepare_receptor"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def summary_template(self) -> str:
        return "Preparing the receptor..."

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
                "name": self.name,
                "description": (
                    "Make a docking receptor from a structure: keep the protein chains and "
                    "exactly the waters, cofactors and metals you name, and remove every other "
                    "hetero group -- which is what strips a holo structure's ligand. Use it to "
                    "dock with chosen waters: pick them from a crystal_waters or "
                    "conserved_waters table by label (e.g. 'A/HOH620'), then call "
                    "vina_dock(receptor_pdb_ref=<this>, remove_water=false). vina_dock cannot "
                    "choose waters itself: remove_water=false keeps every water in the file. "
                    "Use it too before docking into any uploaded or co-folded complex, whose "
                    "ligand is otherwise still in the pocket. A label that names nothing is "
                    "refused, with the labels that do exist."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "structure_ref": {
                            "type": "string",
                            "description": "The structure to prepare, PDB or mmCIF.",
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "chains": {
                            "type": "array", "items": {"type": "string"},
                            "description": (
                                "Protein chains to keep. Default: every protein chain. A chain "
                                "holding a kept water or cofactor is kept as well."
                            ),
                        },
                        "keep_waters": {
                            "description": (
                                "Waters to keep, as labels like 'A/HOH620' (or 'A/620'), or "
                                "'all', or 'none'. Default 'none'."
                            ),
                            "anyOf": [{"type": "array", "items": {"type": "string"}},
                                      {"type": "string", "enum": ["all", "none"]}],
                        },
                        "keep_residues": {
                            "type": "array", "items": {"type": "string"},
                            "description": "Other hetero residues to keep, e.g. a cofactor 'A/HEM601'.",
                        },
                        "keep_metals": {
                            "type": "boolean",
                            "description": "Keep catalytic metal ions (Zn, Mg, Ca, Fe, Mn ...). Default true.",
                        },
                        "description": {"type": "string", "description": "Short description for the receptor."},
                    },
                    "required": ["structure_ref"],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        from api.graph.workflows.pocket import (
            PocketError,
            build_receptor,
            parse_structure,
        )

        if self._storage is None:
            return ToolResult.error("Storage is not available.")
        reference = arguments.get("structure_ref") or ""
        try:
            text = (await self._storage.retrieve(reference)).decode("utf-8", "replace")
        except (InvalidReferenceError, ArtifactNotFoundError):
            return ToolResult.invalid_arguments(f"No structure '{reference}' in this session.")

        waters = arguments.get("keep_waters", "none")
        labels = list(arguments.get("keep_residues") or [])
        mode = ""
        if isinstance(waters, list):
            labels += waters
        elif waters in ("all", "none", None):
            mode = waters or "none"
        else:
            return ToolResult.invalid_arguments("keep_waters must be a list of labels, 'all' or 'none'.")
        try:
            model = parse_structure(text, reference)
            pdb, report = build_receptor(model, arguments.get("chains") or None, labels,
                                         keep_waters=mode, keep_metals=bool(arguments.get("keep_metals", True)))
        except PocketError as exc:
            return ToolResult.invalid_arguments(str(exc))

        stored = await self._storage.store(
            data_type="pdb", content=pdb.encode("utf-8"),
            metadata={"source": self.name, "structure_ref": reference, **report},
            description=arguments.get("description") or _title(report),
        )
        kept_waters = len((report.get("kept") or {}).get("waters") or [])
        return ToolResult.text(
            describe(report, stored),
            metadata={
                "receptor_ref": stored,
                "conserved_waters": kept_waters,
                **report,
            },
        )


def _title(report: dict[str, Any]) -> str:
    kept = report["kept"]
    return (f"receptor, chains {','.join(report['chains'])}, {len(kept['waters'])} water(s)"
            + (f", {len(kept['residues'])} cofactor(s)" if kept["residues"] else ""))


def describe(report: dict[str, Any], reference: str | None) -> str:
    """What is in the receptor, what was taken out, and how to dock into it."""
    kept, removed = report["kept"], report["removed"]
    lines = [f"Receptor {reference}: protein chain(s) {', '.join(report['chains'])}."]
    for kind in ("waters", "residues", "metals"):
        if kept[kind]:
            lines.append(f"Kept {len(kept[kind])} {kind[:-1] if len(kept[kind]) == 1 else kind}: "
                         f"{', '.join(kept[kind])}.")
    gone = [f"{n} {k}" for k, n in removed.items() if n]
    if gone:
        lines.append(f"Removed: {', '.join(gone)} (any bound ligand is among the residues).")
    if kept["waters"]:
        lines.append(f"Dock with vina_dock(receptor_pdb_ref='{reference}', remove_water=false); "
                     "the default would strip these waters back out.")
    return "\n".join(lines)