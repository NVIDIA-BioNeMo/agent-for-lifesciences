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

"""Crystallographic electron-density validation, Mol* volumetric overlays, and paralog pocket comparison."""

from __future__ import annotations

import base64
import json
import logging
import os
from typing import Any, Optional

import numpy as np

from api.storage.service import ArtifactNotFoundError, InvalidReferenceError

from .base import BaseTool, ContainerTool, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)

# Maps up to 2 MB are embedded as base64 in the SSE viewer event so Mol* renders
# immediately even in single-shot/replay views; larger maps stream via artifact URL.
INLINE_MAP_MAX_BYTES = 2 * 1024 * 1024

DEFAULT_PRESETS: dict[str, list[dict[str, Any]]] = {
    "2fofc": [
        {"isovalue": 1.0, "type": "relative", "color": 0x3B82F6, "alpha": 0.45, "wireframe": True, "label": "2mFo-DFc (+1.0 sigma)"},
    ],
    "fofc": [
        {"isovalue": 3.0, "type": "relative", "color": 0x22C55E, "alpha": 0.65, "wireframe": True, "label": "mFo-DFc (+3.0 sigma)"},
        {"isovalue": -3.0, "type": "relative", "color": 0xEF4444, "alpha": 0.65, "wireframe": True, "label": "mFo-DFc (-3.0 sigma)"},
    ],
    "gist": [
        {"isovalue": 1.5, "type": "absolute", "color": 0xEF4444, "alpha": 0.55, "wireframe": False, "label": "Unhappy water (dG >= +1.5 kcal/mol)"},
        {"isovalue": -1.0, "type": "absolute", "color": 0x3B82F6, "alpha": 0.45, "wireframe": False, "label": "Happy water (dG <= -1.0 kcal/mol)"},
    ],
    "diff_gist": [
        {"isovalue": 1.5, "type": "absolute", "color": 0xF97316, "alpha": 0.60, "wireframe": False, "label": "ddG >= +1.5 kcal/mol (displace on-target)"},
        {"isovalue": -1.5, "type": "absolute", "color": 0x06B6D4, "alpha": 0.50, "wireframe": False, "label": "ddG <= -1.5 kcal/mol (displace off-target)"},
    ],
}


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
    raw = content if isinstance(content, bytes) else content.encode("utf-8")
    desc = metadata.get("description") if isinstance(metadata, dict) else None
    try:
        res = await storage.store(data_type, raw, metadata=metadata, description=desc)
    except TypeError:
        res = await storage.store(data_type, raw, metadata=metadata)
    return res if isinstance(res, str) else getattr(res, "reference", str(res))


async def _maybe_inline_map_b64(storage: Any, ref: str) -> Optional[str]:
    """Return base64 map bytes only if size <= INLINE_MAP_MAX_BYTES without loading >64 MiB blobs into RAM."""
    if hasattr(storage, "stat"):
        try:
            size_bytes, _ = await storage.stat(ref)
            if size_bytes > INLINE_MAP_MAX_BYTES:
                return None
        except Exception:
            pass
    raw = await _read_bytes(storage, ref)
    if len(raw) <= INLINE_MAP_MAX_BYTES:
        return base64.b64encode(raw).decode("ascii")
    return None


def _structure_format(ref: str, text: str) -> str:
    low = (ref or "").lower()
    if low.startswith(("mmcif_", "cif_", "annotated_cif_")) or text.lstrip().startswith("data_"):
        return "mmcif"
    return "pdb"


class ValidateDensityTool(ContainerTool):
    """Validate crystal-structure ligand & pocket coordinates against MTZ or CCP4 electron density."""

    name = "validate_density"
    description = (
        "Compute 2mFo-DFc and mFo-DFc electron density maps from an uploaded MTZ file (or "
        "pre-computed CCP4 maps) via gemmi, evaluate ligand and pocket RSCC, RSR, B-factor "
        "ratios, altlocs, partial occupancies, covalent close contacts, and unmodeled difference "
        "density blobs, and save cropped CCP4 maps ready for visualize_density."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 180.0

    @property
    def service_url(self) -> str:
        return os.environ.get("RDKIT_SERVICE_URL", "http://rdkit:8000")

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "structure_ref": {"type": "string", "description": "PDB or mmCIF artifact reference."},
                        "mtz_ref": {"type": "string", "description": "MTZ reflection artifact reference (mtz_*)."},
                        "map_2fofc_ref": {"type": "string", "description": "Pre-computed 2mFo-DFc CCP4 map reference (ccp4_*)."},
                        "map_fofc_ref": {"type": "string", "description": "Optional pre-computed mFo-DFc CCP4 map reference (ccp4_*)."},
                        "ligand_resname": {"type": "string", "description": "Optional 3-letter ligand residue name (auto-detected if omitted)."},
                        "ligand_chain": {"type": "string", "description": "Optional chain ID for ligand selection."},
                        "ligand_resnum": {"type": "integer", "description": "Optional residue number for ligand selection."},
                        "pocket_radius_a": {"type": "number", "default": 5.0},
                        "resolution_a": {"type": "number", "description": "Optional high-resolution limit override (A)."},
                    },
                    "required": ["structure_ref"],
                },
            },
        }

    async def _post_validate(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/density/validate", payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        storage = self._storage
        if storage is None:
            return ToolResult.error("Storage service is required for validate_density.")
        if not arguments.get("mtz_ref") and not arguments.get("map_2fofc_ref"):
            return ToolResult.error("Provide either mtz_ref or map_2fofc_ref.")

        try:
            struct_ref = arguments["structure_ref"]
            struct_text = await _read_text(storage, struct_ref)
            mtz_b64 = base64.b64encode(await _read_bytes(storage, arguments["mtz_ref"])).decode("ascii") if arguments.get("mtz_ref") else None
            m2_b64 = base64.b64encode(await _read_bytes(storage, arguments["map_2fofc_ref"])).decode("ascii") if arguments.get("map_2fofc_ref") else None
            md_b64 = base64.b64encode(await _read_bytes(storage, arguments["map_fofc_ref"])).decode("ascii") if arguments.get("map_fofc_ref") else None
        except (ArtifactNotFoundError, InvalidReferenceError, KeyError) as exc:
            return ToolResult.error(f"Could not read density validation inputs: {exc}")

        payload = {
            "structure_text": struct_text,
            "structure_format": _structure_format(struct_ref, struct_text),
            "mtz_base64": mtz_b64,
            "map_2fofc_base64": m2_b64,
            "map_fofc_base64": md_b64,
            "ligand_resname": arguments.get("ligand_resname"),
            "ligand_chain": arguments.get("ligand_chain"),
            "ligand_resnum": arguments.get("ligand_resnum"),
            "pocket_radius_a": float(arguments.get("pocket_radius_a", 5.0)),
            "resolution_a": arguments.get("resolution_a"),
        }
        resp = await self._post_validate(payload)
        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "Electron density validation failed.")

        two_fofc_ref = await _store_artifact(
            storage,
            "ccp4",
            base64.b64decode(resp["two_fofc_ccp4_base64"]),
            {"filename": "2mFo-DFc_pocket.ccp4", "description": "Cropped 2mFo-DFc electron density map"},
        )
        fofc_ref: Optional[str] = None
        if resp.get("fofc_ccp4_base64"):
            fofc_ref = await _store_artifact(
                storage,
                "ccp4",
                base64.b64decode(resp["fofc_ccp4_base64"]),
                {"filename": "mFo-DFc_pocket.ccp4", "description": "Cropped mFo-DFc difference density map"},
            )

        report_payload = {k: v for k, v in resp.items() if not k.endswith("_base64")}
        report_payload["two_fofc_ref"] = two_fofc_ref
        report_payload["fofc_ref"] = fofc_ref
        report_ref = await _store_artifact(
            storage,
            "json",
            json.dumps(report_payload, indent=2),
            {"filename": "density_validation.json", "description": f"Electron density QC ({resp['verdict']})"},
        )

        lig = resp.get("ligand") or {}
        warnings = resp.get("warnings") or []
        summary_lines = [
            f"Density QC Verdict: **{resp['verdict']}** (resolution {resp.get('resolution_a')} A)",
            f"Ligand: {lig.get('chain')}:{lig.get('resname')}{lig.get('resnum')} | "
            f"RSCC={lig.get('rscc')} | RSR={lig.get('rsr')} | "
            f"B_lig/B_pocket={lig.get('mean_b_factor')}/{lig.get('pocket_mean_b_factor')} "
            f"(ratio={lig.get('b_factor_ratio')})",
            f"Artifacts: two_fofc_ref={two_fofc_ref}"
            + (f", fofc_ref={fofc_ref}" if fofc_ref else "")
            + f", report_ref={report_ref}",
        ]
        if warnings:
            summary_lines.append("Warnings:\n" + "\n".join(f"  - {w}" for w in warnings))
        else:
            summary_lines.append("No density, B-factor, altloc, or unmodeled-blob warnings.")

        return ToolResult.text("\n".join(summary_lines), metadata=report_payload)


class VisualizeDensityTool(BaseTool):
    """Display a structure with 3D volumetric CCP4/MRC maps (2Fo-Fc, Fo-Fc, GIST, or diff-GIST) in Mol*."""

    @property
    def name(self) -> str:
        return "visualize_density"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.INPUT_RETRIEVES

    @property
    def is_async(self) -> bool:
        return False

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Render a protein-ligand structure together with one or more 3D volumetric "
                    "CCP4/MRC maps (X-ray 2mFo-DFc, mFo-DFc, GIST dG water map, or differential "
                    "paralog GIST ddG map) as interactive isosurfaces in the Mol* 3D viewer."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "structure_ref": {"type": "string", "description": "Primary PDB or mmCIF artifact reference."},
                        "maps": {
                            "type": "array",
                            "description": "Volumetric CCP4 map layers to display.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "ref": {"type": "string", "description": "CCP4 artifact reference (ccp4_*)."},
                                    "kind": {"type": "string", "enum": ["2fofc", "fofc", "gist", "diff_gist", "custom"], "default": "2fofc"},
                                    "label": {"type": "string"},
                                    "isovalues": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "isovalue": {"type": "number"},
                                                "type": {"type": "string", "enum": ["relative", "absolute"]},
                                                "color": {"type": "integer"},
                                                "alpha": {"type": "number"},
                                                "wireframe": {"type": "boolean"},
                                                "label": {"type": "string"},
                                            },
                                        },
                                    },
                                },
                                "required": ["ref"],
                            },
                        },
                        "focus_center": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                            "description": "Optional [x, y, z] camera focus center (A).",
                        },
                        "focus_radius_a": {"type": "number", "default": 12.0},
                        "label": {"type": "string"},
                    },
                    "required": ["structure_ref", "maps"],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        storage = self._storage
        if storage is None:
            return ToolResult.error("Storage service is required for visualize_density.")
        struct_ref = arguments.get("structure_ref", "").strip()
        map_specs = arguments.get("maps") or []
        if not struct_ref or not map_specs:
            return ToolResult.error("structure_ref and at least one map spec are required.")

        try:
            struct_text = await _read_text(storage, struct_ref)
        except (ArtifactNotFoundError, InvalidReferenceError) as exc:
            return ToolResult.error(f"Could not read structure '{struct_ref}': {exc}")

        layers: list[dict[str, Any]] = []
        for spec in map_specs:
            mref = (spec.get("ref") or "").strip()
            if not mref:
                continue
            try:
                b64 = await _maybe_inline_map_b64(storage, mref)
            except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                return ToolResult.error(f"Could not read map '{mref}': {exc}")
            kind = spec.get("kind") or "2fofc"
            isos = spec.get("isovalues") or DEFAULT_PRESETS.get(kind, DEFAULT_PRESETS["2fofc"])
            layer: dict[str, Any] = {
                "ref": mref,
                "kind": kind,
                "label": spec.get("label") or f"{kind} ({mref})",
                "url": f"/api/storage/artifact/{mref}/file",
                "isovalues": isos,
            }
            if b64 is not None:
                layer["data_base64"] = b64
            layers.append(layer)

        if not layers:
            return ToolResult.error("No valid CCP4 maps provided.")

        label = arguments.get("label") or f"Density view ({struct_ref})"
        scene: dict[str, Any] = {
            "type": "visualize_density",
            "label": label,
            "receptor": {
                "ref": struct_ref,
                "format": _structure_format(struct_ref, struct_text),
                "data": struct_text,
            },
            "maps": layers,
        }
        if arguments.get("focus_center"):
            scene["focus"] = {
                "center": [float(c) for c in arguments["focus_center"]],
                "radius": float(arguments.get("focus_radius_a", 12.0)),
            }

        return ToolResult.text(
            f"Loaded {struct_ref} with {len(layers)} volumetric map layer(s) into Mol*: "
            + ", ".join(l["label"] for l in layers),
            metadata={"visualization_events": [scene], "map_refs": [l["ref"] for l in layers]},
        )


_NON_LIGAND_HETATMS = frozenset({
    "HOH", "WAT", "DOD", "H2O", "SOL",
    "NA", "CL", "K", "MG", "CA", "ZN", "MN", "FE", "FE2", "FE3", "CU", "NI", "CO", "BR", "IOD",
    "SO4", "PO4", "GOL", "EDO", "DMS", "DMSO", "ACT", "ACE", "FMT", "CIT", "TRS", "MES", "HEP",
    "PEG", "PGE", "MPD", "BME", "DTT", "IMD", "NO3", "CO3", "SCN",
})


def _extract_ca_residues(pdb_text: str) -> list[dict[str, Any]]:
    """Parse CA coordinates, residue identities, and all heavy-atom coordinates from PDB lines."""
    residues: list[dict[str, Any]] = []
    by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    heavy_by_key: dict[tuple[str, int, str], list[np.ndarray]] = {}
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        alt = line[16].strip()
        if alt not in ("", "A", "1"):
            continue
        atom_name = line[12:16].strip()
        element = (line[76:78].strip() if len(line) >= 78 else "").upper()
        is_h = element == "H" or (not element and atom_name.lstrip("0123456789").startswith("H"))
        chain = line[21].strip() or "A"
        resname = line[17:20].strip()
        try:
            resnum = int(line[22:26].strip())
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
        except ValueError:
            continue
        key = (chain, resnum, resname)
        if not is_h:
            heavy_by_key.setdefault(key, []).append(xyz)
        if atom_name == "CA" and key not in by_key:
            entry = {"chain": chain, "resnum": resnum, "resname": resname, "xyz": xyz}
            by_key[key] = entry
            residues.append(entry)
    for key, entry in by_key.items():
        pts = heavy_by_key.get(key)
        entry["heavy_xyz"] = np.stack(pts, axis=0) if pts else entry["xyz"][None, :]
    return residues


def _extract_ligand_heavy_atoms(
    pdb_text: str,
    *,
    pocket_center: Optional[np.ndarray] = None,
    ligand_resname: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Return heavy-atom coordinates (N, 3) of the best-matching bound ligand HETATM, or None."""
    by_lig: dict[tuple[str, int, str], list[np.ndarray]] = {}
    wanted = ligand_resname.strip().upper() if ligand_resname else None
    for line in pdb_text.splitlines():
        if not line.startswith("HETATM") or len(line) < 54:
            continue
        alt = line[16].strip()
        if alt not in ("", "A", "1"):
            continue
        resname = line[17:20].strip().upper()
        if wanted is not None:
            if resname != wanted:
                continue
        elif resname in _NON_LIGAND_HETATMS:
            continue
        atom_name = line[12:16].strip()
        element = (line[76:78].strip() if len(line) >= 78 else "").upper()
        if element == "H" or (not element and atom_name.lstrip("0123456789").startswith("H")):
            continue
        chain = line[21].strip() or "A"
        try:
            resnum = int(line[22:26].strip())
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
        except ValueError:
            continue
        by_lig.setdefault((chain, resnum, resname), []).append(xyz)

    candidates = [
        (key, np.stack(pts, axis=0))
        for key, pts in by_lig.items()
        if len(pts) >= (1 if wanted else 6)
    ]
    if not candidates:
        return None
    if pocket_center is not None:
        # Prefer the ligand closest to the requested pocket center (only if within 10 A)
        best_key, best_pts = min(
            candidates,
            key=lambda kv: float(np.linalg.norm(kv[1] - pocket_center[None, :], axis=1).min()),
        )
        min_dist = float(np.linalg.norm(best_pts - pocket_center[None, :], axis=1).min())
        if wanted is not None or min_dist <= 10.0:
            return best_pts
        return None
    # No pocket center provided: choose the largest non-buffer organic ligand
    _, best_pts = max(candidates, key=lambda kv: len(kv[1]))
    return best_pts


def _kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return rotation R (3x3), translation t (3,), and RMSD aligning `mobile` onto `target`."""
    c_m = mobile.mean(axis=0)
    c_t = target.mean(axis=0)
    P = mobile - c_m
    Q = target - c_t
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = -1.0 if float(np.linalg.det(Vt.T @ U.T)) < 0.0 else 1.0
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = c_t - (R @ c_m)
    aligned = (mobile @ R.T) + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))
    return R, t, rmsd


def _transform_pdb(pdb_text: str, R: np.ndarray, t: np.ndarray) -> str:
    """Apply rigid transformation (R, t) to ATOM/HETATM coordinates of a PDB string."""
    out: list[str] = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            try:
                p = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
                p2 = R @ p + t
                line = f"{line[:30]}{p2[0]:8.3f}{p2[1]:8.3f}{p2[2]:8.3f}{line[54:]}"
            except ValueError:
                pass
        out.append(line)
    return "\n".join(out) + "\n"


class CompareParalogPocketsTool(BaseTool):
    """Superpose on-target and off-target paralog pockets, tabulate substitutions, and visualize with optional GIST/density maps."""

    @property
    def name(self) -> str:
        return "compare_paralog_pockets"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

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
                    "Superpose an off-target paralog onto an on-target receptor using pocket C-alpha "
                    "Kabsch alignment, enumerate conserved vs divergent binding-site residues "
                    "(selectivity handles), and display both structures in Mol* with optional "
                    "differential GIST (ddG) or X-ray electron-density overlays."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "on_target_ref": {"type": "string", "description": "On-target receptor PDB artifact ref."},
                        "off_target_ref": {"type": "string", "description": "Off-target paralog PDB artifact ref."},
                        "pocket_center": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                            "description": "Pocket center [x, y, z] in on-target frame (A).",
                        },
                        "pocket_radius_a": {"type": "number", "default": 10.0},
                        "ligand_resname": {"type": "string", "description": "Optional on-target ligand resname for heavy-atom pocket selection."},
                        "ligand_contact_cutoff_a": {"type": "number", "default": 6.0, "description": "Heavy-atom distance cutoff (A) to the bound ligand when selecting pocket residues."},
                        "ddg_ccp4_ref": {"type": "string", "description": "Optional differential GIST ddG CCP4 map ref."},
                        "map_2fofc_ref": {"type": "string", "description": "Optional on-target 2mFo-DFc CCP4 map ref."},
                        "on_target_label": {"type": "string", "default": "On-target"},
                        "off_target_label": {"type": "string", "default": "Off-target"},
                    },
                    "required": ["on_target_ref", "off_target_ref"],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        storage = self._storage
        if storage is None:
            return ToolResult.error("Storage service is required for compare_paralog_pockets.")
        on_ref = arguments["on_target_ref"]
        off_ref = arguments["off_target_ref"]
        try:
            on_pdb = await _read_text(storage, on_ref)
            off_pdb = await _read_text(storage, off_ref)
        except (ArtifactNotFoundError, InvalidReferenceError) as exc:
            return ToolResult.error(f"Could not read paralog structures: {exc}")

        on_ca = _extract_ca_residues(on_pdb)
        off_ca = _extract_ca_residues(off_pdb)
        if len(on_ca) < 3 or len(off_ca) < 3:
            return ToolResult.error("Both paralog structures require at least 3 CA residues for alignment.")

        # Match residues using chain-aware keys first, then primary-chain sequence alignment fallback
        def _primary_chain_ca(residues: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if not residues:
                return []
            counts: dict[str, int] = {}
            for r in residues:
                counts[r["chain"]] = counts.get(r["chain"], 0) + 1
            best_chain = max(counts, key=lambda c: counts[c])
            return [r for r in residues if r["chain"] == best_chain]

        on_primary = _primary_chain_ca(on_ca)
        off_primary = _primary_chain_ca(off_ca)
        off_by_num = {r["resnum"]: r for r in off_primary}
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for r in on_primary:
            if r["resnum"] in off_by_num:
                pairs.append((r, off_by_num[r["resnum"]]))
        # Check whether direct numbering actually reflects homologous alignment; if identity is low, align by sequence
        if len(pairs) >= 3:
            seq_id = sum(1 for a, b in pairs if a["resname"] == b["resname"]) / len(pairs)
        else:
            seq_id = 0.0
        alignment_method = "direct_resnum"
        if len(pairs) < 3 or seq_id < 0.50:
            from api.graph.workflows.pocket import _one_letter
            from Bio.Align import PairwiseAligner

            try:
                seq_on = "".join(_one_letter(r["resname"]) for r in on_primary)
                seq_off = "".join(_one_letter(r["resname"]) for r in off_primary)
                aligner = PairwiseAligner(
                    mode="global",
                    match_score=2.0,
                    mismatch_score=-1.0,
                    open_gap_score=-3.0,
                    extend_gap_score=-0.5,
                )
                aln = aligner.align(seq_on, seq_off)[0]
                aligned_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
                for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
                    for i, j in zip(range(a0, a1), range(b0, b1)):
                        aligned_pairs.append((on_primary[i], off_primary[j]))
                if len(aligned_pairs) >= 3:
                    pairs = aligned_pairs
                    alignment_method = "sequence_alignment"
                else:
                    logger.warning(
                        "Paralog sequence alignment yielded only %d pairs (on=%s, off=%s)",
                        len(aligned_pairs),
                        on_ref,
                        off_ref,
                    )
            except (ValueError, RuntimeError) as exc:
                logger.warning("Paralog sequence alignment failed (%s); falling back", exc)
                if len(pairs) < 3:
                    n = min(len(on_primary), len(off_primary))
                    pairs = list(zip(on_primary[:n], off_primary[:n]))
                    alignment_method = "positional_fallback"

        explicit_center = (
            np.array(arguments["pocket_center"], dtype=np.float64)
            if arguments.get("pocket_center")
            else None
        )
        radius = float(arguments.get("pocket_radius_a", 10.0))
        ligand_cutoff = float(arguments.get("ligand_contact_cutoff_a", 6.0))
        ligand_resname = arguments.get("ligand_resname")
        lig_pts = _extract_ligand_heavy_atoms(
            on_pdb,
            pocket_center=explicit_center,
            ligand_resname=ligand_resname,
        )

        if explicit_center is not None:
            center = explicit_center
        elif lig_pts is not None:
            center = lig_pts.mean(axis=0)
        else:
            center = np.mean([r["xyz"] for r in on_ca], axis=0)

        def _in_ligand_contact(res: dict[str, Any]) -> bool:
            if lig_pts is None:
                return False
            heavy = res.get("heavy_xyz")
            if heavy is None or len(heavy) == 0:
                heavy = res["xyz"][None, :]
            # Pairwise heavy-atom distance between residue and bound ligand
            diff = heavy[:, None, :] - lig_pts[None, :, :]
            min_d = float(np.sqrt(np.sum(diff * diff, axis=-1)).min())
            return min_d <= ligand_cutoff

        # Select pocket pairs: prefer heavy-atom ligand contacts when a holo ligand is present
        if lig_pts is not None:
            if explicit_center is not None:
                pocket_pairs = [
                    (a, b)
                    for a, b in pairs
                    if _in_ligand_contact(a) or float(np.linalg.norm(a["xyz"] - center)) <= radius
                ]
                pocket_selection_mode = "ligand_heavy_atom_or_ca_radius"
            else:
                pocket_pairs = [(a, b) for a, b in pairs if _in_ligand_contact(a)]
                pocket_selection_mode = "ligand_heavy_atom"
        else:
            pocket_pairs = [(a, b) for a, b in pairs if float(np.linalg.norm(a["xyz"] - center)) <= radius]
            pocket_selection_mode = "ca_radius"

        # Fit Kabsch on pocket pairs (or global pairs if <3 in pocket)
        fit_pairs = pocket_pairs if len(pocket_pairs) >= 3 else pairs
        target_pts = np.stack([a["xyz"] for a, _ in fit_pairs], axis=0)
        mobile_pts = np.stack([b["xyz"] for _, b in fit_pairs], axis=0)
        R, t, rmsd = _kabsch_align(mobile_pts, target_pts)
        aligned_off_pdb = _transform_pdb(off_pdb, R, t)

        aligned_off_ref = await _store_artifact(
            storage,
            "pdb",
            aligned_off_pdb,
            {"filename": f"{off_ref}_aligned_to_{on_ref}.pdb", "description": f"Paralog {off_ref} aligned onto {on_ref}"},
        )

        # Classify conserved vs divergent pocket residues
        conserved: list[dict[str, Any]] = []
        divergent: list[dict[str, Any]] = []
        for a, b in (pocket_pairs or pairs):
            b_aligned = R @ b["xyz"] + t
            ca_shift = round(float(np.linalg.norm(a["xyz"] - b_aligned)), 2)
            entry = {
                "on_residue": f"{a['chain']}:{a['resname']}{a['resnum']}",
                "off_residue": f"{b['chain']}:{b['resname']}{b['resnum']}",
                "chain": a["chain"],
                "resnum": a["resnum"],
                "ca_shift_a": ca_shift,
                "conserved": a["resname"] == b["resname"],
            }
            if entry["conserved"]:
                conserved.append(entry)
            else:
                divergent.append(entry)

        maps: list[dict[str, Any]] = []
        for ref_key, kind, lbl in (
            ("ddg_ccp4_ref", "diff_gist", "Differential GIST ddG"),
            ("map_2fofc_ref", "2fofc", "On-target 2mFo-DFc"),
        ):
            mref = arguments.get(ref_key)
            if mref:
                try:
                    b64 = await _maybe_inline_map_b64(storage, mref)
                except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                    return ToolResult.error(f"Could not read map '{mref}': {exc}")
                layer: dict[str, Any] = {
                    "ref": mref,
                    "kind": kind,
                    "label": lbl,
                    "url": f"/api/storage/artifact/{mref}/file",
                    "isovalues": DEFAULT_PRESETS[kind],
                }
                if b64 is not None:
                    layer["data_base64"] = b64
                maps.append(layer)

        on_label = arguments.get("on_target_label") or f"On-target ({on_ref})"
        off_label = arguments.get("off_target_label") or f"Off-target ({off_ref})"
        scene: dict[str, Any] = {
            "type": "visualize_density",
            "label": f"Paralog pocket comparison: {on_label} vs {off_label}",
            "receptor": {"ref": on_ref, "format": "pdb", "data": on_pdb, "label": on_label},
            "overlay_structures": [
                {"ref": aligned_off_ref, "format": "pdb", "data": aligned_off_pdb, "label": off_label, "color": 0xF59E0B}
            ],
            "highlight_residues": [{"chain": d["chain"], "resnum": d["resnum"]} for d in divergent],
            "maps": maps,
            "focus": {"center": [round(float(c), 3) for c in center], "radius": radius},
        }

        report = {
            "on_target_ref": on_ref,
            "off_target_ref": off_ref,
            "aligned_off_target_ref": aligned_off_ref,
            "alignment_method": alignment_method,
            "pocket_selection_mode": pocket_selection_mode,
            "pocket_ca_rmsd_a": round(rmsd, 3),
            "conserved_count": len(conserved),
            "divergent_count": len(divergent),
            "divergent_residues": divergent,
            "conserved_residues": conserved,
        }
        report_ref = await _store_artifact(
            storage,
            "json",
            json.dumps(report, indent=2),
            {"filename": "paralog_pocket_comparison.json", "description": f"Paralog comparison ({len(divergent)} divergent residues)"},
        )

        div_lines = [
            f"  - {d['on_residue']} -> {d['off_residue']} (CA shift {d['ca_shift_a']} A)"
            for d in divergent[:15]
        ]
        summary = (
            f"Aligned {off_label} onto {on_label} (pocket CA RMSD = {rmsd:.2f} A; "
            f"{len(divergent)} divergent / {len(conserved)} conserved pocket residues).\n"
            f"Artifacts: aligned_off_target_ref={aligned_off_ref}, report_ref={report_ref}\n"
            + ("Selectivity-handle substitutions:\n" + "\n".join(div_lines) if div_lines else "All compared pocket residues are conserved.")
        )
        return ToolResult.text(summary, metadata={**report, "report_ref": report_ref, "visualization_events": [scene]})
