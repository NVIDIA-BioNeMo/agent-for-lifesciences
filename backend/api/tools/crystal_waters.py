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

"""The waters several co-crystal structures agree on, and a receptor holding them.

The crystallographic sibling of ``conserved_waters``. On the paralog ladder it
was the more reliable of the two: where two co-crystals agree on a water, an
apo MD run recovered about half of those waters (``benchmarks/FINDINGS.md``,
2026-11-08). The output has the same shape, so either route's table can be read
the same way and either's labels passed to ``prepare_receptor``.
"""

import logging
from typing import Any

from api.storage import ArtifactNotFoundError, InvalidReferenceError

from .base import BaseTool, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)

MAX_TABLE_ROWS = 25

_STRUCTURE_SCHEMA = {
    "type": "object",
    "properties": {
        "ref": {"type": "string", "description": "A structure that still has its waters.",
                "x-aevom-reference": {"data_type": "pdb"}},
        "chain": {"type": "string", "description": "Protein chain whose pocket is meant; needed when there are several."},
        "ligand": {"type": "string", "description": "Bound ligand defining the site, e.g. '7QZ', 'LIG', 'LIG501', or 'A/LIG501'."},
        "pocket_residues": {"type": "array", "items": {"type": "integer"},
                            "description": "Residue numbers that define the site when no ligand is bound."},
        "label": {"type": "string", "description": "A name for the report, e.g. 'BRD4 BD2'."},
        "group": {"type": "string", "enum": ["target", "counter"],
                  "description": "Optional paralog role for mode='differential' ('target' or 'counter')."},
    },
    "required": ["ref"],
}


class CrystalWatersTool(BaseTool):
    """Match site waters across N superposed co-crystals and report each as seen in k of N.

    Data Flow:
        Input: 2 to 12 structure references with their waters
        Output: a per-water table, and a receptor pdb with the kept waters
    """

    @property
    def name(self) -> str:
        return "crystal_waters"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def summary_template(self) -> str:
        return "Matching crystal waters across structures..."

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
                    "Superpose 2-12 co-crystals on their pocket (sequence-aligned across "
                    "paralogs) to find consensus or differential binding-site waters, H-bond "
                    "partners, and bridging status. Fetch structures with "
                    "fetch_and_clean_pdb(keep_waters=true, keep_ligands=true). Writes a "
                    "receptor with kept waters (dock with remove_water=false); pass table "
                    "labels to prepare_receptor to choose a subset."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "structures": {"type": "array", "items": _STRUCTURE_SCHEMA, "minItems": 2,
                                       "maxItems": 12, "description": "Co-crystals, 2 to 12."},
                        "reference": {"type": "integer", "description": "Reference structure index (default 0)."},
                        "min_fraction": {"type": "number", "description": "Min fraction of structures containing a water (default 1.0)."},
                        "match_a": {"type": "number", "description": "Water match cutoff in A after superposition (default 1.0)."},
                        "site_radius_a": {"type": "number", "description": "Site water radius around anchor in A (default 5.0)."},
                        "max_fit_rms_a": {"type": "number", "description": "Drop structures with pocket RMSD above this (default match_a)."},
                        "max_b_factor": {"type": "number", "description": "Optional max reference B-factor for kept waters."},
                        "max_resolution_a": {"type": "number", "description": "Max structure resolution in A (default 3.5; 0 disables)."},
                        "mode": {"type": "string", "enum": ["consensus", "differential"],
                                 "description": "'consensus' (default) or 'differential' (target_unique/shared/counter_unique via 'group')."},
                        "write_receptor": {"type": "boolean", "description": "Store reference receptor with kept waters (default true)."},
                        "description": {"type": "string", "description": "Label for stored receptor."},
                    },
                    "required": ["structures"],
                },
            },
        }
    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        from api.graph.workflows import crystal_waters as C
        from api.graph.workflows.pocket import (
            PocketError,
            build_receptor,
            parse_structure,
        )

        if self._storage is None:
            return ToolResult.error("Storage is not available.")
        entries = arguments.get("structures") or []
        if not isinstance(entries, list) or not all(isinstance(e, dict) and e.get("ref") for e in entries):
            return ToolResult.invalid_arguments("structures must be a list of {ref, chain, ligand, ...} objects.")

        models, specs = [], []
        for index, entry in enumerate(entries):
            ref = entry["ref"]
            try:
                text = (await self._storage.retrieve(ref)).decode("utf-8", "replace")
            except (InvalidReferenceError, ArtifactNotFoundError):
                return ToolResult.invalid_arguments(f"No structure '{ref}' in this session.")
            try:
                models.append(parse_structure(text, ref))
            except PocketError as exc:
                return ToolResult.invalid_arguments(str(exc))
            specs.append(C.StructureSpec(label=entry.get("label") or ref, chain=entry.get("chain") or None,
                                         ligand=entry.get("ligand") or None,
                                         pocket_residues=list(entry.get("pocket_residues") or []),
                                         group=entry.get("group") or None))

        try:
            outcome = C.consensus_waters(
                models, specs, reference=int(arguments.get("reference", 0)),
                site_radius_a=float(arguments.get("site_radius_a", C.SITE_RADIUS_A)),
                match_a=float(arguments.get("match_a", C.MATCH_A)),
                min_fraction=float(arguments.get("min_fraction", 1.0)),
                max_fit_rms_a=arguments.get("max_fit_rms_a"),
                max_b_factor=arguments.get("max_b_factor"),
                max_resolution_a=_resolution_limit(arguments.get("max_resolution_a")),
                mode=str(arguments.get("mode") or "consensus"),
            )
        except (PocketError, ValueError, TypeError) as exc:
            return ToolResult.invalid_arguments(str(exc))

        report = outcome.report
        receptor_ref = None
        if arguments.get("write_receptor", True) and outcome.keep_labels:
            try:
                pdb, built = build_receptor(outcome.reference_model, [outcome.reference_chain],
                                            outcome.keep_labels)
            except PocketError as exc:
                return ToolResult.error(f"The waters were matched but the receptor could not be written: {exc}")
            receptor_ref = await self._storage.store(
                data_type="pdb", content=pdb.encode("utf-8"),
                metadata={"source": self.name, "structure_refs": [e["ref"] for e in entries],
                          "thresholds": report["thresholds"], "waters_kept": outcome.keep_labels, **built},
                description=arguments.get("description")
                or f"{specs[report['reference']].label} with {len(outcome.keep_labels)} crystal-conserved water(s)",
            )
        return ToolResult.text(
            describe(report, receptor_ref),
            metadata={
                "receptor_ref": receptor_ref,
                "conserved_waters": int(report.get("kept", 0)),
                **report,
            },
        )


def _resolution_limit(value: Any) -> float | None:
    """The schema's resolution limit: absent means the default, 0 means none."""
    from api.graph.workflows.crystal_waters import DEFAULT_MAX_RESOLUTION_A

    if value is None:
        return DEFAULT_MAX_RESOLUTION_A
    value = float(value)
    return value if value > 0 else None


def describe(report: dict[str, Any], receptor_ref: Any) -> str:
    """The structures and their fits, then every site water and why it was or was not kept."""
    t = report["thresholds"]
    structures = report["structures"]
    reference = structures[report["reference"]]
    lines = [(f"{report['kept']} of {report['considered']} site water(s) kept: seen in at least "
              f"{t['min_fraction']:.0%} of the structures, matched within {t['match_a']:g} A, "
              f"site = {t['site_radius_a']:g} A around each structure's anchor. "
              f"Reported in {reference['label']}'s frame and numbering.")]
    for s in structures:
        fit = s["fit"]
        if s["index"] == report["reference"]:
            how = "reference"
        elif fit is None:
            how = "not superposed"
        else:
            how = f"fit {fit['rms_a']:.2f} A on {fit['atoms']} {fit['scope']} CA, {fit['identity']:.0%} identical"
        res = f", {s['resolution_a']:.2f} A" if s.get("resolution_a") else ""
        lines.append(f"  [{s['index']}] {s['label']} chain {s['chain']}, {s['anchor']}{res}: "
                     f"{s['site_waters']} site water(s); {how}"
                     + (f" -- EXCLUDED: {s['excluded']}" if s["excluded"] else ""))
    if report.get("note"):
        lines.append(report["note"])
    for warning in report["warnings"]:
        lines.append(f"Warning: {warning}")

    lines.append("")
    if report.get("mode") == "differential" and report.get("differential_summary"):
        ds = report["differential_summary"]
        lines.append(
            f"Differential water classes: {len(ds['shared'])} shared, "
            f"{len(ds['target_unique'])} target-unique, {len(ds['counter_unique'])} counter-unique."
        )
        for key, title in (
            ("target_unique", "Target-unique"),
            ("counter_unique", "Counter-unique"),
        ):
            if ds[key]:
                items = ", ".join(
                    f"{w['label']}{'*' if w['bridging'] else ''}" for w in ds[key][:10]
                )
                lines.append(f"  {title}: {items}")
        lines.append("")
    lines.append(f"{'#':>3}  {'label':<12} {'seen':>5}  {'spread':>6}  {'B':>5}  kept  partners / reason")
    for w in report["waters"][:MAX_TABLE_ROWS]:
        partners = ", ".join(w["protein_partners"][:3]) or "no protein N/O within 3.5 A"
        if w["bridging"]:
            partners += f"; bridges to {', '.join(w['ligand_partners'][:2])}"
        if w.get("differential_class"):
            partners = f"[{w['differential_class']}] {partners}"
        b = f"{w['b_factor']:.1f}" if w["b_factor"] is not None else "-"
        lines.append(f"{w['index']:>3}  {(w['label'] or '(not in ref)'):<12} {w['seen_in']}/{w['of']:<3} "
                     f"{w['spread_a']:>6.2f}  {b:>5}  {'yes' if w['kept'] else 'no ':>4}  "
                     + (partners if w["kept"] else f"{w['reason']}; {partners}"))
    if len(report["waters"]) > MAX_TABLE_ROWS:
        lines.append(f"... and {len(report['waters']) - MAX_TABLE_ROWS} more, in metadata.")
    lines.append("Partners are heavy atoms within 3.5 A: crystal waters carry no hydrogens.")
    if receptor_ref:
        lines.append("")
        lines.append(f"Receptor with the kept waters: {receptor_ref}. Dock with "
                     f"vina_dock(receptor_pdb_ref='{receptor_ref}', remove_water=false). To keep a "
                     "different set, pass labels from this table to prepare_receptor(keep_waters=[...]).")
    return "\n".join(lines)
