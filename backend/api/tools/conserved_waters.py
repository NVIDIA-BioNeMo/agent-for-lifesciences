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

"""Turn an MD run's hydration sites into a receptor with its conserved waters.

The thresholds are arguments rather than prose because a hydration map cannot
be checked from the result. A receptor built with the wrong occupancy cutoff
still docks, still scores, and still looks like an answer -- which is the
failure `benchmarks/FINDINGS.md` records for the water path already, where a
keep-set that never matched anything printed a count and returned a score
while writing no water at all.
"""

import logging
from typing import Any, Optional

from api.storage import ArtifactNotFoundError, InvalidReferenceError

from .base import BaseTool, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)

MAX_DECISION_ROWS = 25


class ConservedWatersTool(BaseTool):
    """Threshold an MD hydration map and write the surviving waters into a receptor.

    Data Flow:
        Input: a hydration_sites json reference, a receptor pdb, and the
            simulated system the sites are reported in
        Output: a receptor pdb with the conserved waters, ready for
            vina_dock(remove_water=false)
    """

    @property
    def name(self) -> str:
        return "conserved_waters"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def summary_template(self) -> str:
        return "Selecting conserved waters from the hydration map..."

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
                    "Choose which of an MD run's hydration sites are conserved waters, and "
                    "write them into a receptor for docking. Takes the hydration_sites_ref "
                    "from md_simulate. A site is kept when water sat there for at least "
                    "min_occupancy of the run and made at least min_hbonds hydrogen bonds to "
                    "the protein; those two together are what distinguishes a structural "
                    "water from bulk solvent that happened to be passing. Dock the result "
                    "with vina_dock(remove_water=false). Re-running with different thresholds "
                    "is cheap -- it re-reads the map, it does not re-run the simulation. Use "
                    "this when the pocket's water matters and the crystal structure does not "
                    "have it: a low-resolution entry where waters were never modelled, or a "
                    "single structure with no second co-crystal to agree with."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hydration_sites_ref": {
                            "type": "string",
                            "description": "The hydration_sites_ref from a finished md_simulate.",
                            "x-aevom-reference": {"data_type": "json"},
                        },
                        "receptor_ref": {
                            "type": "string",
                            "description": (
                                "The receptor to hydrate: the structure docking will use, "
                                "which need not be the one that was simulated."
                            ),
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "system_ref": {
                            "type": "string",
                            "description": (
                                "The equilibrated system the sites are reported in (the "
                                "md_equilibrate system_ref). Needed to carry the sites into "
                                "the receptor's frame; leave it out only when the receptor is "
                                "itself the structure that was equilibrated."
                            ),
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "min_occupancy": {
                            "type": "number",
                            "description": (
                                "Fraction of the run a site must be occupied. Default 0.5. "
                                "Raising it keeps fewer, better sites; on BRD4 anything above "
                                "about 0.7 started discarding waters the crystal structure has."
                            ),
                        },
                        "min_hbonds": {
                            "type": "integer",
                            "description": (
                                "Hydrogen bonds to the protein a site must make. Default 1. "
                                "Do not raise it to 2 expecting bridging waters: the run is "
                                "apo, so the coordination a bridging water will give the "
                                "ligand is empty, and asking for two protein bonds drops "
                                "them. 0 keeps on occupancy alone and admits waters merely "
                                "enclosed by the pocket."
                            ),
                        },
                        "hbond_occupancy": {
                            "type": "number",
                            "description": (
                                "Fraction of the run a hydrogen bond must hold to count "
                                "towards min_hbonds. Default 0.5."
                            ),
                        },
                        "description": {
                            "type": "string",
                            "description": "Short description for the stored receptor.",
                        },
                    },
                    "required": ["hydration_sites_ref", "receptor_ref"],
                },
            },
        }

    async def _text(self, reference: Optional[str], what: str) -> Optional[str]:
        if not reference:
            return None
        try:
            return (await self._storage.retrieve(reference)).decode("utf-8")
        except (InvalidReferenceError, ArtifactNotFoundError):
            raise _Missing(f"No {what} '{reference}' in this session.")

    async def _resolve_system_ref(
        self,
        hydration_sites_ref: Optional[str],
        system_ref: Optional[str],
    ) -> tuple[Optional[str], Optional[str]]:
        """Resolve ``system_ref``, dereferencing ``openmm_state_*`` checkpoints when possible."""
        note: Optional[str] = None
        if not system_ref and hydration_sites_ref:
            try:
                meta = await self._storage.describe(hydration_sites_ref)
                inferred = (meta.get("metadata") or {}).get("system_ref")
                if inferred and isinstance(inferred, str) and inferred.startswith("pdb_"):
                    return inferred, (
                        f"Resolved system_ref automatically from {hydration_sites_ref} "
                        f"metadata ({inferred})."
                    )
            except (InvalidReferenceError, ArtifactNotFoundError, AttributeError):
                pass
            return None, None

        if system_ref and system_ref.startswith("openmm_state_"):
            inferred = None
            try:
                meta = await self._storage.describe(system_ref)
                inferred = (meta.get("metadata") or {}).get("system_ref")
            except (InvalidReferenceError, ArtifactNotFoundError, AttributeError):
                pass
            if inferred and isinstance(inferred, str) and inferred.startswith("pdb_"):
                return inferred, (
                    f"'{system_ref}' is an OpenMM XML checkpoint, not a system PDB; "
                    f"automatically dereferenced its paired system_ref '{inferred}'."
                )
            raise _Missing(
                f"'{system_ref}' is an OpenMM XML state (openmm_state_*), not a PDB structure. "
                "Pass md_equilibrate's system_ref (pdb_...) instead."
            )
        return system_ref, note

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        from api.graph.workflows.hydration import (
            DEFAULT_HBOND_OCCUPANCY,
            DEFAULT_MIN_HBONDS,
            DEFAULT_MIN_OCCUPANCY,
            HydrationError,
            conserved_waters,
            load_sites,
            protein_only,
        )
        from api.graph.workflows.pocket import PocketError, parse_structure

        if self._storage is None:
            return ToolResult.error("Storage is not available.")
        try:
            resolved_system_ref, resolution_note = await self._resolve_system_ref(
                arguments.get("hydration_sites_ref"),
                arguments.get("system_ref"),
            )
            report_text = await self._text(arguments.get("hydration_sites_ref"), "hydration map")
            receptor_text = await self._text(arguments.get("receptor_ref"), "receptor")
            system_text = await self._text(resolved_system_ref, "equilibrated system")
        except _Missing as exc:
            return ToolResult.invalid_arguments(str(exc))

        try:
            report = load_sites(report_text or "")
            receptor_model = parse_structure(receptor_text or "", "receptor")
            system_model = (parse_structure(protein_only(system_text), "system")
                            if system_text else None)
            outcome = conserved_waters(
                report,
                receptor_model,
                system_model,
                min_occupancy=float(arguments.get("min_occupancy", DEFAULT_MIN_OCCUPANCY)),
                min_hbonds=int(arguments.get("min_hbonds", DEFAULT_MIN_HBONDS)),
                hbond_occupancy=float(arguments.get("hbond_occupancy", DEFAULT_HBOND_OCCUPANCY)),
            )
        except (HydrationError, PocketError, ValueError) as exc:
            return ToolResult.invalid_arguments(str(exc))

        if resolution_note:
            outcome["warnings"] = [resolution_note, *outcome["warnings"]]

        reference = await self._storage.store(
            data_type="pdb",
            content=outcome["receptor_pdb"].encode("utf-8"),
            metadata={
                "source": self.name,
                "hydration_sites_ref": arguments.get("hydration_sites_ref"),
                "receptor_ref": arguments.get("receptor_ref"),
                "system_ref": resolved_system_ref,
                "waters_kept": outcome["kept"],
                "thresholds": outcome["thresholds"],
                "fit": outcome["fit"],
            },
            description=arguments.get("description")
            or f"receptor with {outcome['kept']} conserved water(s)",
        )
        structured = {key: value for key, value in outcome.items() if key != "receptor_pdb"}
        return ToolResult.text(_describe(outcome, reference),
                               metadata={"receptor_ref": reference, **structured})


class _Missing(Exception):
    """An input reference was not in the session."""


def _describe(outcome: dict[str, Any], reference: str) -> str:
    """What was kept, what was not, and why -- the part that is worth reading."""
    thresholds = outcome["thresholds"]
    kept, considered = outcome["kept"], outcome["considered"]
    decisions = outcome["decisions"]
    lines = [
        f"{kept} of {considered} hydration site(s) kept as conserved water, at "
        f"occupancy >= {thresholds['min_occupancy']:g} and >= {thresholds['min_hbonds']} "
        f"hydrogen bond(s) held for >= {thresholds['hbond_occupancy']:g} of the run"
        + (f", over {outcome['frames']} frames." if outcome.get("frames") else "."),
    ]
    if kept == 0 and considered:
        best = max((d["occupancy"] for d in decisions), default=0.0)
        most = max((d["hbonds"] for d in decisions), default=0)
        lines.append(
            f"Nothing cleared the thresholds. The best-occupied site reached {best:.2f} and the "
            f"most-bonded made {most}. That is a real answer -- this pocket's water may just be "
            f"bulk -- but if you expected waters here, loosen min_occupancy or min_hbonds and "
            f"look at the table before trusting either number."
        )
    elif not considered:
        lines.append(
            "The map has no sites at all above the run's occupancy floor, so there is nothing "
            "to threshold. Check that the run was restrained and recorded the whole system."
        )
    if outcome.get("fit"):
        fit = outcome["fit"]
        lines.append(
            f"Sites carried into the receptor's frame on {fit['atoms']} {fit['scope']} CA "
            f"atoms at {fit['rms_a']:.2f} A."
        )
    for warning in outcome["warnings"]:
        lines.append(f"Warning: {warning}")
    lines.append("")
    lines.append(f"{'site':>4}  {'occ':>5}  {'hb':>3}  kept  reason")
    for decision in decisions[:MAX_DECISION_ROWS]:
        lines.append(
            f"{decision['index']:>4}  {decision['occupancy']:>5.2f}  {decision['hbonds']:>3}  "
            f"{'yes' if decision['kept'] else 'no ':>4}  {decision['reason']}"
        )
    if len(decisions) > MAX_DECISION_ROWS:
        lines.append(f"... and {len(decisions) - MAX_DECISION_ROWS} more.")
    if kept:
        lines.append("")
        lines.append(
            f"Receptor with its water: {reference}. Dock into it with "
            f"vina_dock(receptor_pdb_ref='{reference}', remove_water=false) -- the default "
            f"would strip the waters straight back out."
        )
    return "\n".join(lines)
