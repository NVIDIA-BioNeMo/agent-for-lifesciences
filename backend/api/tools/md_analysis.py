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

"""MD post-simulation thermodynamics & interaction analysis tools (GIST, differential GIST, ProLIF)."""

from __future__ import annotations

import base64
import json
import logging
from typing import Any, Optional

from api.storage.service import ArtifactNotFoundError, InvalidReferenceError

from .base import ContainerTool, DataIOCategory, ToolResult
from .md import md_service_url

logger = logging.getLogger(__name__)


async def _read_bytes(storage: Any, ref: str) -> bytes:
    raw = await storage.retrieve(ref)
    if isinstance(raw, bytes):
        return raw
    if isinstance(raw, str):
        return raw.encode("utf-8")
    content = getattr(raw, "content", raw)
    return content if isinstance(content, bytes) else str(content).encode("utf-8")


async def _read_text(storage: Any, ref: str) -> str:
    return (await _read_bytes(storage, ref)).decode("utf-8", errors="replace")


async def _store_artifact(storage: Any, data_type: str, content: bytes | str, metadata: dict[str, Any]) -> str:
    """Store artifact as UTF-8 bytes with description passed explicitly to SessionScopedStorage."""
    raw = content if isinstance(content, bytes) else content.encode("utf-8")
    desc = metadata.get("description") if isinstance(metadata, dict) else None
    try:
        res = await storage.store(data_type, raw, metadata=metadata, description=desc)
    except TypeError:
        res = await storage.store(data_type, raw, metadata=metadata)
    return res if isinstance(res, str) else getattr(res, "reference", str(res))


def _presign_http_url(storage: Any, ref: str, expires_s: int = 900) -> Optional[str]:
    """Return a presigned HTTP(S) GET URL when blob storage supports streaming directly to services/md."""
    if getattr(storage, "blobs", None) is None or not hasattr(storage, "presign_get"):
        return None
    try:
        url = storage.presign_get(ref, expires_s=expires_s)
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            return url
    except Exception as exc:
        logger.debug("presign_get unavailable for %s (%s); falling back to inline payload", ref, exc)
    return None


def _infer_traj_format(ref: str) -> str:
    low = (ref or "").lower()
    if low.startswith("xtc_"):
        return "xtc"
    if low.startswith("dcd_"):
        return "dcd"
    if low.startswith("pdb_"):
        return "pdb"
    return "xtc"


class MdGistTool(ContainerTool):
    """Compute thermodynamic GIST water free-energy grids (dG = dE - TdS) from a solvated MD trajectory."""

    name = "md_gist"
    description = (
        "Run Grid Inhomogeneous Solvation Theory (GIST) on a solvated MD trajectory to "
        "quantify pocket hydration thermodynamics (dE_sw, dE_ww, -TdS_trans, -TdS_orient, "
        "dG relative to bulk TIP3P-FB), classify unhappy/happy water sites, and export "
        "CCP4/OpenDX volumetric maps for Mol* visualization."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 600.0

    @property
    def service_url(self) -> str:
        return md_service_url() or "http://md:8000"

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "topology_ref": {"type": "string", "description": "Solvated system PDB artifact ref."},
                        "trajectory_ref": {"type": "string", "description": "Trajectory XTC, DCD, or multi-model PDB ref."},
                        "center_x": {"type": "number", "description": "Binding pocket center X (A)."},
                        "center_y": {"type": "number", "description": "Binding pocket center Y (A)."},
                        "center_z": {"type": "number", "description": "Binding pocket center Z (A)."},
                        "box_size_a": {"type": "number", "default": 16.0, "description": "Cubic GIST grid edge (A)."},
                        "spacing_a": {"type": "number", "default": 0.5, "description": "Voxel spacing (A)."},
                        "water_model": {"type": "string", "default": "tip3pfb", "enum": ["tip3pfb", "tip3p", "opc", "tip4pew"]},
                        "gO_threshold": {"type": "number", "default": 2.0, "description": "Minimum oxygen density gO to cluster a site."},
                        "prmtop_ref": {
                            "type": "string",
                            "description": "Optional AMBER prmtop artifact ref (e.g., prmtop_ref from md_equilibrate) for true force-field solute-water enthalpy (dE_sw).",
                        },
                        "allow_approximate_enthalpy": {
                            "type": "boolean",
                            "default": False,
                            "description": "Opt-in fallback to approximate element charges if prmtop_ref is unavailable (default False: omit dE_sw instead of fabricating charges).",
                        },
                    },
                    "required": ["topology_ref", "trajectory_ref", "center_x", "center_y", "center_z"],
                },
            },
        }

    async def _post_gist(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/analyze/gist", payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        storage = self._storage
        if storage is None:
            return ToolResult.error("Storage service is required for md_gist.")
        try:
            top_pdb = await _read_text(storage, arguments["topology_ref"])
            traj_ref = arguments["trajectory_ref"]
            traj_url = _presign_http_url(storage, traj_ref)
            traj_b64: Optional[str] = None
            if traj_url is None:
                traj_bytes = await _read_bytes(storage, traj_ref)
                traj_b64 = base64.b64encode(traj_bytes).decode("ascii")
            prmtop_ref = arguments.get("prmtop_ref")
            prmtop_url: Optional[str] = None
            prmtop_text: Optional[str] = None
            if prmtop_ref:
                prmtop_url = _presign_http_url(storage, prmtop_ref)
                if prmtop_url is None:
                    prmtop_text = await _read_text(storage, prmtop_ref)
        except (ArtifactNotFoundError, InvalidReferenceError, KeyError) as exc:
            return ToolResult.error(f"Could not read MD inputs: {exc}")

        payload: dict[str, Any] = {
            "topology_pdb": top_pdb,
            "trajectory_format": _infer_traj_format(traj_ref),
            "center_x": float(arguments["center_x"]),
            "center_y": float(arguments["center_y"]),
            "center_z": float(arguments["center_z"]),
            "box_size_a": float(arguments.get("box_size_a", 16.0)),
            "spacing_a": float(arguments.get("spacing_a", 0.5)),
            "water_model": arguments.get("water_model", "tip3pfb"),
            "gO_threshold": float(arguments.get("gO_threshold", 2.0)),
            "allow_approximate_enthalpy": bool(arguments.get("allow_approximate_enthalpy", False)),
        }
        if traj_url is not None:
            payload["trajectory_url"] = traj_url
        else:
            payload["trajectory_base64"] = traj_b64
        if prmtop_url is not None:
            payload["prmtop_url"] = prmtop_url
        elif prmtop_text is not None:
            payload["prmtop_text"] = prmtop_text
        resp = await self._post_gist(payload)
        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "GIST analysis failed.")

        ccp4_bytes = base64.b64decode(resp["dG_ccp4_base64"])
        ccp4_ref = await _store_artifact(
            storage,
            "ccp4",
            ccp4_bytes,
            {"filename": "gist_dG.ccp4", "description": f"GIST dG water thermodynamics map ({resp['water_model']})"},
        )
        dx_ref = await _store_artifact(
            storage,
            "dx",
            resp["dG_dx"],
            {"filename": "gist_dG.dx", "description": "GIST dG OpenDX grid (bincenter)"},
        )
        sites = resp.get("sites") or []
        sites_ref = await _store_artifact(
            storage,
            "json",
            json.dumps(
                {
                    "water_model": resp["water_model"],
                    "eww_bulk_kcal_mol": resp["eww_bulk_kcal_mol"],
                    "enthalpy_mode": resp.get("enthalpy_mode"),
                    "warnings": resp.get("warnings") or [],
                    "origin_a": resp["origin_a"],
                    "spacing_a": resp["spacing_a"],
                    "sites": sites,
                },
                indent=2,
            ),
            {"filename": "gist_sites.json", "description": f"GIST clustered hydration sites ({len(sites)})"},
        )

        unhappy = [s for s in sites if s["classification"] == "unhappy"]
        happy = [s for s in sites if s["classification"] == "happy"]
        warnings = resp.get("warnings") or []
        site_lines = [
            f"  - {s['site_id']} [{s['classification']}]: dG={s['dG_kcal_mol']:+.2f} kcal/mol "
            f"(dE={s['dE_tot_kcal_mol']:+.2f}, -TdS={s['minus_TdS_tot_kcal_mol']:+.2f}, "
            f"gO={s['gO_max']:.1f}) at ({s['x']:.1f}, {s['y']:.1f}, {s['z']:.1f})"
            for s in sites[:12]
        ]
        warn_block = ("\nWarnings:\n" + "\n".join(f"  - {w}" for w in warnings)) if warnings else ""
        summary = (
            f"GIST ({resp['water_model']}, Eww_bulk={resp['eww_bulk_kcal_mol']} kcal/mol, "
            f"engine={resp['engine']}, enthalpy_mode={resp.get('enthalpy_mode', 'forcefield')}) "
            f"identified {len(sites)} hydration site(s): {len(unhappy)} unhappy (displaceable, dG >= +1.5), "
            f"{len(happy)} happy (structural, dG <= -1.0).\n"
            f"Artifacts: ccp4_map={ccp4_ref}, dx_map={dx_ref}, sites={sites_ref}\n"
            + ("Top sites:\n" + "\n".join(site_lines) if site_lines else "No high-density sites above threshold.")
            + warn_block
        )
        return ToolResult.text(
            summary,
            metadata={
                "dG_ccp4_ref": ccp4_ref,
                "dG_dx_ref": dx_ref,
                "sites_ref": sites_ref,
                "water_model": resp["water_model"],
                "enthalpy_mode": resp.get("enthalpy_mode"),
                "warnings": warnings,
                "unhappy_count": len(unhappy),
                "happy_count": len(happy),
                "sites": sites,
            },
        )


class MdGistCompareTool(ContainerTool):
    """Compare on-target vs off-target GIST maps to find paralog selectivity hydration hotspots (ddG)."""

    name = "md_gist_compare"
    description = (
        "Compute differential paralog GIST free-energy maps (ddG = dG_on - dG_off) between "
        "two target hydration grids, align pockets when receptor PDBs are supplied, and "
        "highlight waters that are displaceable in the on-target but conserved in the off-target."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 300.0

    @property
    def service_url(self) -> str:
        return md_service_url() or "http://md:8000"

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "on_target_ccp4_ref": {"type": "string", "description": "On-target GIST dG CCP4 artifact ref."},
                        "off_target_ccp4_ref": {"type": "string", "description": "Off-target GIST dG CCP4 artifact ref."},
                        "on_target_pdb_ref": {"type": "string", "description": "Optional on-target receptor PDB ref for Kabsch pocket alignment."},
                        "off_target_pdb_ref": {"type": "string", "description": "Optional off-target receptor PDB ref for Kabsch pocket alignment."},
                        "ddg_threshold_kcal_mol": {"type": "number", "default": 1.5},
                    },
                    "required": ["on_target_ccp4_ref", "off_target_ccp4_ref"],
                },
            },
        }

    async def _post_compare(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/analyze/gist-compare", payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        storage = self._storage
        if storage is None:
            return ToolResult.error("Storage service is required for md_gist_compare.")
        try:
            on_bytes = await _read_bytes(storage, arguments["on_target_ccp4_ref"])
            off_bytes = await _read_bytes(storage, arguments["off_target_ccp4_ref"])
            on_pdb = await _read_text(storage, arguments["on_target_pdb_ref"]) if arguments.get("on_target_pdb_ref") else None
            off_pdb = await _read_text(storage, arguments["off_target_pdb_ref"]) if arguments.get("off_target_pdb_ref") else None
        except (ArtifactNotFoundError, InvalidReferenceError, KeyError) as exc:
            return ToolResult.error(f"Could not read GIST maps: {exc}")

        resp = await self._post_compare(
            {
                "on_target_ccp4_base64": base64.b64encode(on_bytes).decode("ascii"),
                "off_target_ccp4_base64": base64.b64encode(off_bytes).decode("ascii"),
                "on_target_pdb": on_pdb,
                "off_target_pdb": off_pdb,
                "ddg_threshold_kcal_mol": float(arguments.get("ddg_threshold_kcal_mol", 1.5)),
            }
        )
        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "Differential GIST comparison failed.")

        ddg_ccp4 = base64.b64decode(resp["ddG_ccp4_base64"])
        ddg_ref = await _store_artifact(
            storage,
            "ccp4",
            ddg_ccp4,
            {"filename": "diff_gist_ddG.ccp4", "description": "Differential paralog GIST ddG map (kcal/mol)"},
        )
        hotspots = resp.get("hotspots") or []
        lines = [
            f"  - {h['hotspot_id']} ({h['selectivity_cue']}): ddG={h['ddG_kcal_mol']:+.2f} kcal/mol "
            f"(on={h['dG_on_kcal_mol']:+.2f}, off={h['dG_off_kcal_mol']:+.2f}) at ({h['x']:.1f}, {h['y']:.1f}, {h['z']:.1f})"
            for h in hotspots[:10]
        ]
        summary = (
            f"Differential GIST (pocket_aligned={resp['pocket_aligned']}) found {len(hotspots)} "
            f"selectivity hydration hotspot(s) (|ddG| >= {resp['ddg_threshold_kcal_mol']} kcal/mol).\n"
            f"Artifact: ddG_ccp4_ref={ddg_ref}\n"
            + ("\n".join(lines) if lines else "No differential hydration hotspots above threshold.")
        )
        return ToolResult.text(
            summary,
            metadata={
                "ddG_ccp4_ref": ddg_ref,
                "pocket_aligned": resp["pocket_aligned"],
                "hotspots": hotspots,
            },
        )


class MdInteractionsTool(ContainerTool):
    """Analyze protein-ligand interaction persistence (ProLIF) and dynamic water bridges across MD frames."""

    name = "md_interactions"
    description = (
        "Compute per-residue protein-ligand non-covalent interaction occupancies (H-bonds, "
        "hydrophobic, pi-stacking, salt bridges, halogen, metal contacts via ProLIF) and "
        "persistent water-mediated bridges across an explicit-solvent MD trajectory."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 600.0

    @property
    def service_url(self) -> str:
        return md_service_url() or "http://md:8000"

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "topology_ref": {"type": "string", "description": "Complex topology PDB artifact ref."},
                        "trajectory_ref": {"type": "string", "description": "MD trajectory XTC, DCD, or PDB artifact ref."},
                        "ligand_resname": {"type": "string", "description": "Optional 3-letter ligand residue name (auto-detected if omitted)."},
                        "ligand_sdf_ref": {
                            "type": "string",
                            "description": "Optional ligand SDF artifact ref (e.g., ligands_ref from md_equilibrate) to preserve exact bond orders, aromaticity, and formal charges in ProLIF.",
                        },
                        "stride": {"type": "integer", "default": 1, "description": "Frame stride for analysis."},
                        "min_occupancy": {"type": "number", "default": 0.05},
                    },
                    "required": ["topology_ref", "trajectory_ref"],
                },
            },
        }

    async def _post_interactions(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/analyze/interactions", payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        storage = self._storage
        if storage is None:
            return ToolResult.error("Storage service is required for md_interactions.")
        try:
            top_pdb = await _read_text(storage, arguments["topology_ref"])
            traj_ref = arguments["trajectory_ref"]
            traj_url = _presign_http_url(storage, traj_ref)
            traj_b64: Optional[str] = None
            if traj_url is None:
                traj_bytes = await _read_bytes(storage, traj_ref)
                traj_b64 = base64.b64encode(traj_bytes).decode("ascii")
            ligand_sdf = (
                await _read_text(storage, arguments["ligand_sdf_ref"])
                if arguments.get("ligand_sdf_ref")
                else None
            )
        except (ArtifactNotFoundError, InvalidReferenceError, KeyError) as exc:
            return ToolResult.error(f"Could not read trajectory inputs: {exc}")

        payload: dict[str, Any] = {
            "topology_pdb": top_pdb,
            "trajectory_format": _infer_traj_format(traj_ref),
            "ligand_resname": arguments.get("ligand_resname"),
            "ligand_sdf": ligand_sdf,
            "stride": int(arguments.get("stride", 1)),
            "min_occupancy": float(arguments.get("min_occupancy", 0.05)),
        }
        if traj_url is not None:
            payload["trajectory_url"] = traj_url
        else:
            payload["trajectory_base64"] = traj_b64

        resp = await self._post_interactions(payload)
        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "MD interaction analysis failed.")

        report_ref = await _store_artifact(
            storage,
            "json",
            json.dumps(resp, indent=2),
            {"filename": "md_interactions.json", "description": f"ProLIF + water-bridge analysis ({resp['ligand_resname']})"},
        )
        contacts = resp.get("residue_contacts") or []
        bridges = resp.get("water_bridges") or []
        warnings = resp.get("warnings") or []
        c_lines = [
            f"  - {c['residue']}: " + ", ".join(f"{k}={v*100:.0f}%" for k, v in c["interactions"].items())
            for c in contacts[:12]
        ]
        b_lines = [
            f"  - {b['residue']} <-> HOH <-> {resp['ligand_resname']}: {b['occupancy']*100:.0f}% ({b['frames']}/{b['total_frames']} frames)"
            for b in bridges[:8]
        ]
        warn_block = ("\nWarnings:\n" + "\n".join(f"  - {w}" for w in warnings)) if warnings else ""
        summary = (
            f"Analyzed {resp['frames_analyzed']} frame(s) for ligand {resp['ligand_resname']} "
            f"(engine={resp['engine']}). Artifact: {report_ref}\n"
            + ("Persistent contacts:\n" + "\n".join(c_lines) + "\n" if c_lines else "No direct contacts above floor.\n")
            + ("Water-mediated bridges:\n" + "\n".join(b_lines) if b_lines else "No persistent water bridges detected.")
            + warn_block
        )
        return ToolResult.text(summary, metadata={**resp, "report_ref": report_ref})
