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

"""Open Apache-2.0 hierarchical synthon screening (V-SYNTHES style) BackgroundTool.

Orchestrates the 3-stage pipeline without any proprietary/Enamine catalog dependencies:
  Stage 1: RDKit `/vsynths/prepare-mels` -> Vina `/dock-library` (MEL docking)
  Stage 2: RDKit `/vsynths/triage-poses` (45 deg cone `free_depth` + `burial` triage)
  Stage 3: RDKit `/vsynths/enumerate` (2-component SMIRKS + `forbidden_smarts`/`molecule_gates`)
           -> Vina `/dock-library` -> optional GNINA `/rescore`
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import uuid
from typing import Any, Optional

import httpx

from api.storage.service import ArtifactNotFoundError, InvalidReferenceError

from .base import (
    BackgroundSubmitError,
    BackgroundTool,
    DataIOCategory,
    JobPoll,
    JobStep,
    SubmittedJob,
    ToolResult,
)
from .gnina import gnina_service_url

logger = logging.getLogger(__name__)


def _rdkit_url() -> str:
    return os.environ.get("RDKIT_SERVICE_URL", "http://rdkit:8000").rstrip("/")


def _vina_url() -> str:
    return os.environ.get("VINA_SERVICE_URL", "http://vina:8000").rstrip("/")


async def _read_text(storage: Any, ref: str) -> str:
    raw = await storage.retrieve(ref)
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        return raw
    content = getattr(raw, "content", raw)
    return content.decode("utf-8", errors="replace") if isinstance(content, bytes) else str(content)


async def _store_artifact(storage: Any, data_type: str, content: bytes | str, metadata: dict[str, Any]) -> str:
    raw = content if isinstance(content, bytes) else content.encode("utf-8")
    desc = metadata.get("description") if isinstance(metadata, dict) else None
    try:
        res = await storage.store(data_type, raw, metadata=metadata, description=desc)
    except TypeError:
        res = await storage.store(data_type, raw, metadata=metadata)
    return res if isinstance(res, str) else getattr(res, "reference", str(res))


def _join_sdf_records(blocks: list[str]) -> str:
    """Join SDF blocks cleanly without doubling $$$$ terminators or stripping title lines."""
    out: list[str] = []
    for blk in blocks:
        if not blk or not blk.strip():
            continue
        cleaned = blk.rstrip("\r\n")
        if not cleaned.endswith("$$$$"):
            cleaned += "\n$$$$"
        out.append(cleaned)
    return "\n".join(out) + ("\n" if out else "")


def _parse_building_blocks_text(text: str) -> list[dict[str, str]]:
    blocks: list[dict[str, str]] = []
    if text.lstrip().startswith(("[", "{")):
        parsed = json.loads(text)
        rows = parsed if isinstance(parsed, list) else parsed.get("building_blocks") or parsed.get("hits") or []
        for i, r in enumerate(rows):
            if isinstance(r, dict) and r.get("smiles"):
                blocks.append({"id": str(r.get("id") or f"BB_{i+1}"), "smiles": r["smiles"], "catalog": str(r.get("catalog") or "user_open")})
        return blocks
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if lines and "," in lines[0] and "smiles" in lines[0].lower():
        for i, row in enumerate(csv.DictReader(io.StringIO(text))):
            smi = row.get("smiles") or row.get("SMILES") or ""
            if smi:
                blocks.append({"id": row.get("id") or f"BB_{i+1}", "smiles": smi, "catalog": row.get("catalog") or "user_open"})
        return blocks
    for i, ln in enumerate(lines):
        parts = ln.split()
        blocks.append({"id": parts[1] if len(parts) > 1 else f"BB_{i+1}", "smiles": parts[0], "catalog": parts[2] if len(parts) > 2 else "user_open"})
    return blocks


class SynthonScreenTool(BackgroundTool):
    """3-stage open RDKit V-SYNTHES hierarchical synthon screening background job."""

    name = "synthon_screen"
    job_type = "SynthonScreen"

    @property
    def step_based(self) -> bool:
        return True

    @property
    def service_url(self) -> str:
        return _rdkit_url()
    description = (
        "Run open Apache-2.0 hierarchical synthon screening (V-SYNTHES style) over open "
        "building blocks (CC BY 4.0 SAVI-2020 / ZINC BB-Now / built-in open seed catalog / "
        "user building-block library; zero Enamine catalogs). Stage 1 caps & docks Minimal "
        "Enumeration Library (MEL) synthons; Stage 2 triages docked MEL poses via 45 deg cone "
        "exit-vector clearance and pocket burial; Stage 3 enumerates 2-component SMIRKS products, "
        "applies forbidden_smarts & molecule_gates, docks full molecules, and optionally GNINA-rescores."
    )
    data_io_category = DataIOCategory.BOTH

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "receptor_ref": {"type": "string", "description": "Target receptor PDB artifact ref."},
                        "center_x": {"type": "number"},
                        "center_y": {"type": "number"},
                        "center_z": {"type": "number"},
                        "size_x": {"type": "number", "default": 20.0},
                        "size_y": {"type": "number", "default": 20.0},
                        "size_z": {"type": "number", "default": 20.0},
                        "reaction_ids": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": [
                                    "amide_coupling",
                                    "sulfonamide_coupling",
                                    "suzuki_coupling",
                                    "reductive_amination",
                                    "snar_heteroaryl",
                                    "urea_formation",
                                ],
                            },
                            "default": ["amide_coupling", "sulfonamide_coupling", "suzuki_coupling"],
                        },
                        "building_blocks_ref": {"type": "string", "description": "Optional user building-block CSV/SMILES/JSON ref."},
                        "max_mels": {"type": "integer", "default": 80, "minimum": 4, "maximum": 1000},
                        "top_mels": {"type": "integer", "default": 12, "minimum": 1, "maximum": 100},
                        "max_products": {"type": "integer", "default": 100, "minimum": 1, "maximum": 500},
                        "min_free_depth_a": {"type": "number", "default": 3.5},
                        "min_burial": {"type": "number", "default": 0.15},
                        "forbidden_smarts": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Substructure SMARTS patterns excluded during Stage 3 enumeration.",
                        },
                        "required_smarts": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Substructure SMARTS patterns required during Stage 3 enumeration.",
                        },
                        "exhaustiveness": {"type": "integer", "default": 4},
                        "rescore_gnina": {"type": "boolean", "default": True},
                    },
                    "required": ["receptor_ref", "center_x", "center_y", "center_z"],
                },
            },
        }

    async def _post_rdkit(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=180.0) as client:
            r = await client.post(f"{_rdkit_url()}{path}", json=payload)
            r.raise_for_status()
            return r.json()

    async def _dock_batch(
        self,
        receptor_pdb: str,
        ligands: list[dict[str, Any]],
        box: dict[str, float],
        exhaustiveness: int,
    ) -> list[dict[str, Any]]:
        """Dock ligands in <=64-ligand chunks against services/vina /dock-library and normalize output."""
        clamped_box = {
            "center_x": float(box["center_x"]),
            "center_y": float(box["center_y"]),
            "center_z": float(box["center_z"]),
            "size_x": max(5.0, min(30.0, float(box.get("size_x", 20.0)))),
            "size_y": max(5.0, min(30.0, float(box.get("size_y", 20.0)))),
            "size_z": max(5.0, min(30.0, float(box.get("size_z", 20.0)))),
        }
        all_rows: list[dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=600.0) as client:
            for start in range(0, len(ligands), 64):
                chunk = ligands[start : start + 64]
                payload = {
                    "receptor_pdb": receptor_pdb,
                    "ligands": [{"name": lig["id"], "smiles": lig["smiles"]} for lig in chunk],
                    **clamped_box,
                    "exhaustiveness": max(1, int(exhaustiveness)),
                    "num_modes": 1,
                }
                r = await client.post(f"{_vina_url()}/dock-library", json=payload)
                r.raise_for_status()
                data = r.json()
                if not data.get("success", True) and not (data.get("results") or data.get("poses")):
                    raise RuntimeError(f"Vina /dock-library failed: {data.get('error')}")
                for entry in data.get("results") or data.get("poses") or []:
                    if not isinstance(entry, dict) or not entry.get("success", True):
                        continue
                    cid = entry.get("name") or entry.get("id") or entry.get("compound_id") or ""
                    aff = entry.get("best_affinity")
                    if aff is None:
                        aff = entry.get("affinity_kcal_mol")
                    if aff is None:
                        aff = entry.get("affinity")
                    pose_sdf = entry.get("pose_sdf") or entry.get("sdf") or ""
                    if not pose_sdf and isinstance(entry.get("poses"), list) and entry["poses"]:
                        first_pose = entry["poses"][0]
                        if isinstance(first_pose, dict):
                            pose_sdf = first_pose.get("sdf") or ""
                            if aff is None:
                                aff = first_pose.get("affinity_kcal_mol")
                    all_rows.append(
                        {
                            "id": cid,
                            "name": cid,
                            "smiles": entry.get("smiles") or "",
                            "affinity_kcal_mol": aff,
                            "pose_sdf": pose_sdf,
                        }
                    )
        return all_rows

    async def _rescore_gnina(self, receptor_pdb: str, sdf_blocks: list[str]) -> list[dict[str, Any]]:
        gurl = gnina_service_url()
        if not gurl or not sdf_blocks:
            return []
        joined = _join_sdf_records(sdf_blocks)
        async with httpx.AsyncClient(timeout=300.0) as client:
            r = await client.post(
                f"{gurl.rstrip('/')}/rescore",
                json={"receptor_pdb": receptor_pdb, "ligands_sdf": joined, "minimize": False, "device": "auto"},
            )
            r.raise_for_status()
            data = r.json()
            if not data.get("success", True):
                raise RuntimeError(data.get("error") or "GNINA /rescore returned success=false")
            return data.get("poses") or []

    async def run_pipeline(self, arguments: dict[str, Any], storage: Any, progress_cb=None) -> dict[str, Any]:
        receptor_ref = arguments["receptor_ref"]
        try:
            receptor_pdb = await _read_text(storage, receptor_ref)
        except (ArtifactNotFoundError, InvalidReferenceError) as exc:
            raise BackgroundSubmitError(f"Could not read receptor '{receptor_ref}': {exc}", invalid_arguments=True)

        user_blocks = None
        if arguments.get("building_blocks_ref"):
            try:
                user_blocks = _parse_building_blocks_text(await _read_text(storage, arguments["building_blocks_ref"]))
            except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                raise BackgroundSubmitError(f"Could not read building_blocks_ref: {exc}", invalid_arguments=True)

        box = {
            "center_x": float(arguments["center_x"]),
            "center_y": float(arguments["center_y"]),
            "center_z": float(arguments["center_z"]),
            "size_x": float(arguments.get("size_x", 20.0)),
            "size_y": float(arguments.get("size_y", 20.0)),
            "size_z": float(arguments.get("size_z", 20.0)),
        }
        exhaustiveness = int(arguments.get("exhaustiveness", 4))

        # Stage 1: Prepare MELs
        if progress_cb:
            await progress_cb({"phase": "stage1_prepare_mels", "fraction": 0.1})
        s1 = await self._post_rdkit(
            "/vsynths/prepare-mels",
            {
                "reaction_ids": arguments.get("reaction_ids"),
                "building_blocks": user_blocks,
                "max_mels": int(arguments.get("max_mels", 80)),
            },
        )
        if not s1.get("success") or not s1.get("mels"):
            raise RuntimeError(s1.get("error") or "Stage 1 produced no MEL synthons.")
        mels = s1["mels"]

        # Stage 1b: Dock MELs
        if progress_cb:
            await progress_cb({"phase": "stage1_dock_mels", "fraction": 0.25, "num_mels": len(mels)})
        mel_by_id = {m["mel_id"]: m for m in mels}
        docked_mels = await self._dock_batch(
            receptor_pdb,
            [{"id": m["mel_id"], "smiles": m["mel_smiles"]} for m in mels],
            box,
            exhaustiveness=max(2, exhaustiveness // 2),
        )

        # Stage 2: Triage MEL poses using fragment_link cone depth & burial
        if progress_cb:
            await progress_cb({"phase": "stage2_triage_exit_vectors", "fraction": 0.45})
        triage_inputs = []
        for dm in docked_mels:
            mid = dm.get("id") or dm.get("compound_id")
            meta = mel_by_id.get(mid, {})
            sdf = dm.get("pose_sdf") or dm.get("sdf") or ""
            score = dm.get("affinity_kcal_mol") if dm.get("affinity_kcal_mol") is not None else dm.get("affinity", 0.0)
            if sdf:
                triage_inputs.append({**meta, "mel_id": mid, "sdf": sdf, "score": score})

        s2 = await self._post_rdkit(
            "/vsynths/triage-poses",
            {
                "receptor_pdb": receptor_pdb,
                "poses": triage_inputs,
                "min_free_depth_a": float(arguments.get("min_free_depth_a", 3.5)),
                "min_burial": float(arguments.get("min_burial", 0.15)),
                "top_k": int(arguments.get("top_mels", 12)),
            },
        )
        if not s2.get("success"):
            raise RuntimeError(s2.get("error") or "Stage 2 exit-vector triage failed.")
        selected_mels = s2.get("selected_mels") or []

        # Stage 3a: Enumerate 2-component products & filter via molecule_gates + forbidden_smarts
        if progress_cb:
            await progress_cb({"phase": "stage3_enumerate_and_gate", "fraction": 0.60, "surviving_mels": len(selected_mels)})
        s3_enum = await self._post_rdkit(
            "/vsynths/enumerate",
            {
                "selected_mels": selected_mels,
                "building_blocks": user_blocks,
                "max_products": int(arguments.get("max_products", 100)),
                "forbidden_smarts": arguments.get("forbidden_smarts"),
                "required_smarts": arguments.get("required_smarts"),
            },
        )
        if not s3_enum.get("success"):
            raise RuntimeError(s3_enum.get("error") or "Stage 3 enumeration failed.")
        products = s3_enum.get("products") or []

        # Stage 3b: Dock enumerated full products
        if progress_cb:
            await progress_cb({"phase": "stage3_dock_products", "fraction": 0.78, "num_products": len(products)})
        prod_by_id = {p["id"]: p for p in products}
        docked_prods = (
            await self._dock_batch(
                receptor_pdb,
                [{"id": p["id"], "smiles": p["smiles"]} for p in products],
                box,
                exhaustiveness=exhaustiveness,
            )
            if products
            else []
        )

        # Stage 3c: Optional GNINA CNN rescoring (match by pose_index as well as compound_id)
        use_gnina = bool(arguments.get("rescore_gnina", True)) and bool(gnina_service_url())
        gnina_by_id: dict[str, dict[str, Any]] = {}
        if use_gnina and docked_prods:
            if progress_cb:
                await progress_cb({"phase": "stage3_gnina_rescore", "fraction": 0.90})
            sdfs: list[str] = []
            sdf_cids: list[str] = []
            for d in docked_prods:
                sdf = d.get("pose_sdf") or d.get("sdf") or ""
                cid = d.get("id") or d.get("name") or d.get("compound_id") or ""
                if sdf and cid:
                    sdfs.append(sdf)
                    sdf_cids.append(cid)
            if sdfs:
                try:
                    for idx, g in enumerate(await self._rescore_gnina(receptor_pdb, sdfs)):
                        pidx = g.get("pose_index")
                        if isinstance(pidx, int) and 0 <= pidx < len(sdf_cids):
                            gnina_by_id[sdf_cids[pidx]] = g
                        else:
                            gid = g.get("compound_id") or g.get("name")
                            if gid:
                                gnina_by_id[gid] = g
                            elif idx < len(sdf_cids):
                                gnina_by_id[sdf_cids[idx]] = g
                except Exception as exc:
                    logger.warning("GNINA rescoring in synthon_screen skipped: %s", exc)

        ranked: list[dict[str, Any]] = []
        sdf_blocks: list[str] = []
        for d in docked_prods:
            cid = d.get("id") or d.get("name") or d.get("compound_id") or ""
            pmeta = prod_by_id.get(cid, {})
            aff = d.get("affinity_kcal_mol") if d.get("affinity_kcal_mol") is not None else d.get("affinity")
            g = gnina_by_id.get(cid, {})
            entry = {
                "id": cid,
                "compound": cid,
                "smiles": pmeta.get("smiles") or d.get("smiles", ""),
                "reaction_id": pmeta.get("reaction_id"),
                "synthon_a": pmeta.get("synthon_a"),
                "synthon_b": pmeta.get("synthon_b"),
                "affinity_kcal_mol": aff,
                "vina_affinity": aff,
                "cnn_score": g.get("cnn_score"),
                "cnn_affinity": g.get("cnn_affinity"),
                "cnn_vs": g.get("cnn_vs"),
                "mw": pmeta.get("mw"),
                "logp": pmeta.get("logp"),
                "qed": pmeta.get("qed"),
            }
            ranked.append(entry)
            sdf = g.get("sdf") or d.get("pose_sdf") or d.get("sdf")
            if sdf:
                sdf_blocks.append(sdf)

        if any(r.get("cnn_vs") is not None for r in ranked):
            ranked.sort(
                key=lambda r: (
                    r.get("cnn_vs") is not None,
                    r["cnn_vs"] if r.get("cnn_vs") is not None else -999.0,
                ),
                reverse=True,
            )
        else:
            ranked.sort(
                key=lambda r: (
                    r.get("vina_affinity") is None,
                    r["vina_affinity"] if r.get("vina_affinity") is not None else 0.0,
                )
            )

        poses_sdf_ref = (
            await _store_artifact(
                storage,
                "sdf",
                _join_sdf_records(sdf_blocks),
                {"filename": "vsynths_hits.sdf", "description": f"Open V-SYNTHES docked hits ({len(sdf_blocks)})", "receptor_ref": receptor_ref},
            )
            if sdf_blocks
            else None
        )
        summary_payload = {
            "receptor_ref": receptor_ref,
            "stage1_mels": len(mels),
            "virtual_space_size": s1.get("virtual_space_size", 0),
            "stage2_passed": s2.get("num_passed", 0),
            "stage2_selected": selected_mels,
            "stage3_enumerated": s3_enum.get("num_enumerated", 0),
            "stage3_passed_gates": s3_enum.get("num_passed_gates", 0),
            "gnina_rescored": bool(gnina_by_id),
            "poses_sdf_ref": poses_sdf_ref,
            "poses_ref": poses_sdf_ref,
            "hits": ranked,
            "top_hits": ranked[:25],
        }
        report_ref = await _store_artifact(
            storage,
            "json",
            json.dumps(summary_payload, indent=2),
            {"filename": "vsynths_report.json", "description": f"Open V-SYNTHES screening report ({len(ranked)} hits)"},
        )
        summary_payload["report_ref"] = report_ref
        summary_payload["artifact_refs"] = [r for r in (poses_sdf_ref, report_ref) if r]
        if progress_cb:
            await progress_cb({"phase": "completed", "fraction": 1.0})
        return summary_payload

    async def submit(self, arguments: dict[str, Any]) -> SubmittedJob:
        storage = self._storage
        if storage is None:
            raise BackgroundSubmitError("Storage service is required for synthon_screen.")
        receptor_ref = (arguments.get("receptor_ref") or "").strip()
        if not receptor_ref:
            raise BackgroundSubmitError("receptor_ref is required.", invalid_arguments=True)
        try:
            await _read_text(storage, receptor_ref)
        except (ArtifactNotFoundError, InvalidReferenceError) as exc:
            raise BackgroundSubmitError(f"Could not read receptor '{receptor_ref}': {exc}", invalid_arguments=True)

        upstream_id = f"vsynths_{uuid.uuid4().hex[:12]}"
        manifest_ref = await _store_artifact(
            storage,
            "json",
            json.dumps({"arguments": arguments}),
            {"filename": f"{upstream_id}_manifest.json", "description": "Open V-SYNTHES screening manifest"},
        )
        return SubmittedJob(
            upstream_id=upstream_id,
            message=f"Submitted Open V-SYNTHES 3-stage hierarchical synthon screen on {receptor_ref}.",
            progress={"phase": "stage1_prepare_mels", "fraction": 0.05},
            result={"manifest_ref": manifest_ref},
        )

    async def step(self, job: dict[str, Any], storage: Any) -> JobStep:
        state = dict(job.get("result") or {})
        manifest = json.loads(await _read_text(storage, state["manifest_ref"]))
        try:
            summary = await self.run_pipeline(manifest["arguments"], storage)
            return JobStep(
                done=True,
                progress={"phase": "completed", "fraction": 1.0, "hits": len(summary.get("hits") or [])},
                checkpoint=summary,
            )
        except Exception as exc:
            return JobStep(done=False, error=str(exc))

    async def poll(self, upstream_id: str) -> JobPoll:
        return JobPoll(status="running", progress={})

    async def collect(self, job: dict[str, Any], storage: Any, poll: JobPoll) -> dict[str, Any]:
        result = dict(job.get("result") or {})
        result.pop("manifest_ref", None)
        if poll.details:
            result.update(poll.details)
        return result

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Synchronous fallback execution (also used by tests and non-worker paths)."""
        if self._storage is None:
            return ToolResult.error("Storage service is required for synthon_screen.")
        try:
            summary = await self.run_pipeline(arguments, self._storage)
        except Exception as exc:
            return ToolResult.error(f"Open V-SYNTHES synthon screening failed: {exc}")

        hits = summary["hits"]
        top_lines = [
            f"  {i + 1}. {h['id']} [{h.get('reaction_id')}]: Vina={h.get('vina_affinity')} kcal/mol"
            + (f", CNN_VS={h['cnn_vs']:.2f}" if h.get("cnn_vs") is not None else "")
            + f" | QED={h.get('qed')} | {h['smiles']}"
            for i, h in enumerate(hits[:12])
        ]
        text = (
            f"Open V-SYNTHES hierarchical screen completed (virtual space ~{summary['virtual_space_size']}): "
            f"Stage 1={summary['stage1_mels']} MELs -> Stage 2={summary['stage2_passed']} exit-vector-passing MELs -> "
            f"Stage 3={summary['stage3_passed_gates']}/{summary['stage3_enumerated']} gate-passing products docked"
            + (" + GNINA rescored." if summary["gnina_rescored"] else ".")
            + f"\nArtifacts: poses_sdf_ref={summary['poses_sdf_ref']}, report_ref={summary['report_ref']}\n"
            + ("Top hits:\n" + "\n".join(top_lines) if top_lines else "No hits survived screening.")
        )
        return ToolResult.text(text, metadata=summary)
