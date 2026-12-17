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

"""Shared async PoseBusters validation helper for docking and folding tools.

Calls ``POST /pose-validate`` on the RDKit service to check ligand geometry and
protein-ligand steric clashes on poses produced by ``vina_dock``,
``dock_library``, ``boltz2``, and ``openfold3``.

Validation annotates and warns prominently on failures rather than discarding
computed structures, and degrades gracefully (returning ``None``) if the RDKit
service is temporarily unavailable.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

import httpx

from api.storage import ArtifactNotFoundError, InvalidReferenceError

from .base import ContainerTool, DataIOCategory, ToolResult

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 120.0


def _rdkit_url() -> str:
    return os.environ.get("RDKIT_SERVICE_URL", "http://rdkit:8000").split(",")[0].rstrip("/")


def _format_http_error(exc: Exception, timeout: float) -> str:
    """Format an HTTP/JSON error so blank-message timeouts stay diagnostic."""
    name = type(exc).__name__
    detail = str(exc).strip()
    if detail:
        return f"{name}: {detail}"
    if isinstance(exc, httpx.TimeoutException):
        return f"{name}: timed out after {timeout:.0f}s"
    return name


def _server_timeout_s(client_timeout: float) -> float:
    """Server-side deadline kept safely below the HTTP ReadTimeout."""
    return max(5.0, float(client_timeout) - 10.0)


async def validate_docked_poses(
    receptor_pdb: str,
    ligands: list[dict[str, Any]],
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    include_energy_ratio: bool = True,
) -> Optional[dict[str, Any]]:
    """Run batch PoseBusters validation on docked ligands against one receptor PDB."""
    if not receptor_pdb or not ligands:
        return None
    if isinstance(receptor_pdb, bytes):
        raise TypeError("validate_docked_poses expects receptor_pdb as str, got bytes")
    payload: dict[str, Any] = {
        "receptor_pdb": receptor_pdb,
        "ligands": ligands,
        "include_energy_ratio": bool(include_energy_ratio),
        "timeout_s": _server_timeout_s(timeout),
    }
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{_rdkit_url()}/pose-validate",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning(
            "PoseBusters validation unavailable for docked poses: %s",
            _format_http_error(exc, timeout),
        )
        return None
    if not isinstance(data, dict) or not data.get("success"):
        logger.warning(
            "PoseBusters validation returned error: %s",
            (data or {}).get("error") if isinstance(data, dict) else data,
        )
        return None
    return data


async def validate_complex_structure(
    *,
    complex_mmcif: Optional[str] = None,
    complex_pdb: Optional[str] = None,
    ligand_chains: Optional[list[dict[str, Any]]] = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> Optional[dict[str, Any]]:
    """Run PoseBusters validation on small-molecule ligands inside a predicted complex."""
    if not complex_mmcif and not complex_pdb:
        return None
    if isinstance(complex_mmcif, bytes) or isinstance(complex_pdb, bytes):
        raise TypeError("validate_complex_structure expects text str, got bytes")
    # Skip structures that carry no ligand coordinates (e.g. protein-only or
    # stub fixtures without HETATM / Cartesian coordinate columns).
    if complex_mmcif and ("HETATM" not in complex_mmcif or "Cartn_x" not in complex_mmcif):
        return None
    if complex_pdb and "HETATM" not in complex_pdb:
        return None
    payload: dict[str, Any] = {"timeout_s": _server_timeout_s(timeout)}
    if complex_mmcif:
        payload["complex_mmcif"] = complex_mmcif
    if complex_pdb:
        payload["complex_pdb"] = complex_pdb
    if ligand_chains:
        payload["ligand_chains"] = ligand_chains
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{_rdkit_url()}/pose-validate",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning(
            "PoseBusters validation unavailable for complex: %s",
            _format_http_error(exc, timeout),
        )
        return None
    if not isinstance(data, dict) or not data.get("success"):
        logger.warning(
            "PoseBusters validation returned error: %s",
            (data or {}).get("error") if isinstance(data, dict) else data,
        )
        return None
    return data


def _format_clash(clash: Optional[dict[str, Any]]) -> str:
    if not isinstance(clash, dict):
        return ""
    res = clash.get("receptor_residue") or "?"
    ratom = clash.get("receptor_atom") or "?"
    lelem = clash.get("ligand_element") or "?"
    dist = clash.get("distance_a")
    if dist is not None:
        return f"worst clash {dist:.2f} A ({lelem} vs {res}:{ratom})"
    return f"clash with {res}:{ratom}"


def format_pose_validation_note(
    validation: Optional[dict[str, Any]],
    *,
    batch: bool = False,
) -> str:
    """Format a concise status or prominent warning block for tool output."""
    if not validation:
        return ""
    results = validation.get("results") or []
    if not results:
        return ""

    total = int(validation.get("total", len(results)))
    passed = int(validation.get("passed", sum(1 for r in results if r.get("passes_all"))))
    failed_rows = [r for r in results if not r.get("passes_all")]

    if not batch and total == 1:
        row = results[0]
        min_d = row.get("min_protein_ligand_distance_a")
        dist_str = f", min protein-ligand distance {min_d:.2f} A" if min_d is not None else ""
        if row.get("passes_all"):
            return f"- PoseBusters geometry validation: PASSED (all checks clear{dist_str})\n"
        checks_str = ", ".join(row.get("failed_checks") or ["unknown"])
        clash_str = _format_clash(row.get("worst_clash"))
        extra = f"; {clash_str}" if clash_str else ""
        return (
            f"- WARNING — PoseBusters geometry validation FAILED ({checks_str}"
            f"{dist_str}{extra}). Inspect this pose carefully before trusting "
            "its score or interactions.\n"
        )

    if not failed_rows:
        return (
            f"- PoseBusters geometry validation: {passed}/{total} ligand pose(s) "
            "passed all steric and bond-geometry checks.\n"
        )

    lines = [
        f"- WARNING — PoseBusters geometry validation: {len(failed_rows)}/{total} "
        f"ligand pose(s) FAILED steric or chemical-geometry checks "
        f"({passed}/{total} passed):"
    ]
    for row in failed_rows[:5]:
        checks_str = ", ".join((row.get("failed_checks") or ["unknown"])[:4])
        clash_str = _format_clash(row.get("worst_clash"))
        min_d = row.get("min_protein_ligand_distance_a")
        detail_parts = [checks_str]
        if clash_str:
            detail_parts.append(clash_str)
        elif min_d is not None:
            detail_parts.append(f"min dist {min_d:.2f} A")
        lines.append(f"  * {row.get('name', '?')}: {'; '.join(detail_parts)}")
    if len(failed_rows) > 5:
        lines.append(f"  * ... and {len(failed_rows) - 5} more failed pose(s).")
    return "\n".join(lines) + "\n"


async def compute_boltz_fragment_drift(
    *,
    complex_mmcif: str,
    fragment_sdfs: list[str],
    pocket_pdb: str,
    template_smiles: Optional[str] = None,
    pocket_contacts: Optional[list[tuple[str, int]]] = None,
    ligand_chain: Optional[str] = None,
    timeout: float = 60.0,
) -> Optional[dict[str, Any]]:
    """Measure pocket-CA aligned per-fragment heavy-atom RMSD via RDKit service."""
    if not complex_mmcif or not fragment_sdfs or not pocket_pdb:
        return None
    payload: dict[str, Any] = {
        "complex_structure": complex_mmcif,
        "fragment_sdfs": fragment_sdfs,
        "pocket_pdb": pocket_pdb,
    }
    if template_smiles:
        payload["template_smiles"] = template_smiles
    if pocket_contacts:
        payload["pocket_contacts"] = [[str(ch), int(rs)] for ch, rs in pocket_contacts]
    if ligand_chain:
        payload["ligand_chain"] = ligand_chain
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{_rdkit_url()}/fragment-pose-drift",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Boltz fragment pose drift check skipped (%s)",
            _format_http_error(exc, timeout),
        )
        return None
    if not isinstance(data, dict) or not data.get("success"):
        logger.warning(
            "Boltz fragment pose drift failed: %s",
            (data or {}).get("error") if isinstance(data, dict) else "bad response",
        )
        return None
    return data


def format_fragment_drift_note(drift: Optional[dict[str, Any]]) -> str:
    """Format pocket-CA aligned per-fragment RMSD results cleanly for tool output."""
    if not drift:
        return ""
    per_frag = drift.get("per_fragment") or []
    if not per_frag:
        return ""
    parts = []
    for item in per_frag:
        idx = item.get("fragment_index", "?")
        rmsd = item.get("rmsd_angstrom")
        if rmsd is None:
            parts.append(f"frag_{idx}=UNMATCHED")
        else:
            tag = "PASS" if item.get("within_2A") else "FAIL>=2A"
            chiral_note = "" if item.get("chiral_matched", True) else " [chiral mismatch]"
            parts.append(f"frag_{idx}={rmsd:.2f} A ({tag}{chiral_note})")
    ca_rmsd = drift.get("pocket_ca_rmsd")
    ca_txt = f", pocket CA RMSD {ca_rmsd:.2f} A" if ca_rmsd is not None else ""
    max_r = drift.get("max_fragment_rmsd")
    verdict = "PASS (<2.0 A)" if drift.get("all_within_2A") else "DRIFTED (>=2.0 A -- fix anchoring or linker geometry before micro-tweaking)"
    max_txt = f"; max={max_r:.2f} A" if max_r is not None else ""
    return f"- Fragment pose drift (pocket-CA aligned{ca_txt}): {', '.join(parts)}{max_txt} -> {verdict}\n"


def _split_sdf_for_validation(sdf_text: str) -> list[tuple[str, str]]:
    """Split a single- or multi-record SDF into ``(name, sdf_block)`` tuples."""
    blocks: list[tuple[str, str]] = []
    cur: list[str] = []
    for line in sdf_text.splitlines():
        cur.append(line)
        if line.strip() == "$$$$":
            block = "\n".join(cur)
            if "M  END" in block:
                title = (cur[0].strip() if cur else "") or f"pose_{len(blocks) + 1}"
                blocks.append((title, block))
            cur = []
    tail = "\n".join(cur)
    if tail.strip() and "M  END" in tail:
        title = (cur[0].strip() if cur else "") or f"pose_{len(blocks) + 1}"
        blocks.append((title, tail.rstrip("\r\n") + "\n$$$$"))
    return blocks


class PoseValidateTool(ContainerTool):
    """Standalone PoseBusters steric & bond-geometry validation on docked/co-folded poses."""

    @property
    def name(self) -> str:
        return "pose_validate"

    @property
    def summary_template(self) -> str:
        return "Running PoseBusters geometry & steric validation..."

    @property
    def service_url(self) -> str:
        return _rdkit_url()

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.BOTH

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Run PoseBusters chemical-geometry and protein-ligand steric-clash validation "
                    "on either (a) a receptor PDB + single/multi-record ligand SDF (`receptor_pdb_ref` + "
                    "`poses_sdf_ref`), or (b) a folded/docked protein-ligand complex (`complex_ref`, "
                    "PDB or mmCIF). Checks bond lengths, bond angles, internal steric clashes, aromatic "
                    "ring planarity, double-bond flatness, minimum protein-ligand heavy-atom distance, "
                    "and steric clashes. Stores the full per-pose JSON report."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "receptor_pdb_ref": {
                            "type": "string",
                            "description": (
                                "Stored receptor PDB reference (pdb_...) paired with poses_sdf_ref."
                            ),
                        },
                        "poses_sdf_ref": {
                            "type": "string",
                            "description": (
                                "Stored single- or multi-record ligand poses SDF reference (sdf_...)."
                            ),
                        },
                        "complex_ref": {
                            "type": "string",
                            "description": (
                                "Alternative to receptor_pdb_ref + poses_sdf_ref: stored protein-ligand "
                                "complex reference (pdb_... or mmcif_...)."
                            ),
                        },
                        "template_smiles": {
                            "type": "string",
                            "description": (
                                "Optional canonical SMILES template for bond-order/connectivity verification."
                            ),
                        },
                    },
                    "required": [],
                },
            },
        }

    async def execute(self, params: dict[str, Any]) -> ToolResult:
        if not self._storage:
            return ToolResult.error("Artifact storage is not configured for pose_validate.")

        receptor_pdb_ref = params.get("receptor_pdb_ref")
        poses_sdf_ref = params.get("poses_sdf_ref")
        complex_ref = params.get("complex_ref")
        template_smiles = params.get("template_smiles")

        has_pair = bool(receptor_pdb_ref and poses_sdf_ref)
        if not has_pair and not complex_ref:
            return ToolResult.error(
                "Provide either (receptor_pdb_ref + poses_sdf_ref) or complex_ref."
            )

        try:
            input_refs: list[str] = []
            if has_pair:
                rec_bytes = await self._storage.retrieve(receptor_pdb_ref)
                sdf_bytes = await self._storage.retrieve(poses_sdf_ref)
                rec_text = rec_bytes.decode("utf-8", errors="replace")
                sdf_text = sdf_bytes.decode("utf-8", errors="replace")
                records = _split_sdf_for_validation(sdf_text)
                if not records:
                    return ToolResult.error(
                        f"No valid SDF records found in {poses_sdf_ref}."
                    )
                ligands = [
                    {
                        "name": title,
                        "sdf": block,
                        **(
                            {"template_smiles": template_smiles}
                            if template_smiles
                            else {}
                        ),
                    }
                    for title, block in records
                ]
                validation = await validate_docked_poses(rec_text, ligands)
                input_refs = [receptor_pdb_ref, poses_sdf_ref]
            else:
                comp_bytes = await self._storage.retrieve(complex_ref)
                comp_text = comp_bytes.decode("utf-8", errors="replace")
                is_mmcif = complex_ref.startswith("data:mmcif:") or "data_" in comp_text[:200]
                validation = await validate_complex_structure(
                    complex_mmcif=comp_text if is_mmcif else None,
                    complex_pdb=None if is_mmcif else comp_text,
                )
                input_refs = [complex_ref]
        except (ArtifactNotFoundError, InvalidReferenceError) as exc:
            return ToolResult.error(str(exc))
        except Exception as exc:
            logger.exception("pose_validate failed")
            return ToolResult.error(f"pose_validate failed: {exc}")

        if not validation:
            return ToolResult.error(
                "PoseBusters validation service returned no result (check RDKit service health "
                "or verify that the input complex contains a ligand HETATM)."
            )

        results = validation.get("results") or []
        total = int(validation.get("total", len(results)))
        passed = int(validation.get("passed", sum(1 for r in results if r.get("passes_all"))))
        failed = total - passed

        report_ref = await self._storage.store(
            data_type="json",
            content=json.dumps(validation, indent=2).encode("utf-8"),
            metadata={
                "source": "pose_validate",
                "input_refs": input_refs,
                "total": total,
                "passed": passed,
                "failed": failed,
            },
            description=f"PoseBusters validation report ({passed}/{total} passed)",
        )

        note = format_pose_validation_note(validation, batch=total > 1)
        lines = [
            f"PoseBusters Validation Complete ({passed}/{total} passed, {failed} failed).",
            f"Report reference: {report_ref}",
            "",
            note.rstrip(),
        ]
        return ToolResult.data_reference(
            reference=report_ref,
            data_type="json",
            message="\n".join(lines),
            metadata={
                "total": total,
                "passed": passed,
                "failed": failed,
                "results": results[:10],
            },
        )

