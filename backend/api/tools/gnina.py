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

"""GNINA CNN rescoring and multi-conformer / altloc ensemble docking tools."""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
import uuid
from typing import Any, Optional

from api.graph.workflows.pocket import extract_altloc_ensemble
from api.storage.service import ArtifactNotFoundError, InvalidReferenceError

from .base import (
    BackgroundSubmitError,
    BackgroundTool,
    ContainerTool,
    DataIOCategory,
    JobPoll,
    JobStep,
    SubmittedJob,
    ToolResult,
)

logger = logging.getLogger(__name__)

#: Poses sent per POST /rescore request to services/gnina.
#: Default 32 keeps CPU-only GNINA rescore chunks safely within request/lease windows.
GNINA_RESCORE_CHUNK_SIZE = int(os.environ.get("AEVOM_GNINA_CHUNK_SIZE", "32"))

#: Max ligands per Vina /dock-library call (services/vina validates <= 64).
VINA_LIBRARY_CHUNK_SIZE = 64

#: Gas constant * temperature at 300 K in kcal/mol for Boltzmann ensemble weighting.
RT_300K_KCAL_MOL = 0.0019872041 * 300.0

_SDF_TAG_RE = re.compile(r"^>\s*<([^>]+)>")


def gnina_service_url() -> str:
    """Return the first configured GNINA microservice URL, or empty string if disabled."""
    raw = os.environ.get("GNINA_SERVICE_URL", "").strip()
    if not raw:
        return ""
    return raw.split(",")[0].strip().rstrip("/")


def _vina_service_url() -> str:
    raw = os.environ.get("VINA_SERVICE_URL", "http://vina:8000").strip()
    return raw.split(",")[0].strip().rstrip("/")


async def _retrieve_text(storage: Any, ref: str) -> tuple[str, str]:
    """Read artifact text & inferred format from either SessionScopedStorage (bytes) or legacy test mocks."""
    raw = await storage.retrieve(ref)
    fmt = ""
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    elif isinstance(raw, str):
        text = raw
    else:
        content = getattr(raw, "content", raw)
        text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else str(content)
        meta = getattr(raw, "metadata", None)
        fmt = getattr(meta, "format", "") or ""
    if not fmt:
        prefix = ref.split("_", 1)[0].lower() if "_" in ref else ""
        if prefix in ("pdb", "pdbqt", "sdf", "mol", "csv", "tsv", "smi", "json", "cif", "mmcif"):
            fmt = prefix
    return text, fmt


async def _store_text(
    storage: Any,
    data_type: str,
    content: str,
    *,
    filename: str = "",
    description: str = "",
    metadata: Optional[dict[str, Any]] = None,
) -> str:
    """Store text artifact using real SessionScopedStorage (data_type, bytes, metadata, description)
    with fallback for unit-test mock storages."""
    raw_bytes = content.encode("utf-8")
    meta = dict(metadata or {})
    if filename:
        meta.setdefault("filename", filename)
    if description:
        meta.setdefault("description", description)
    try:
        res = await storage.store(data_type, raw_bytes, metadata=meta, description=description or None)
    except TypeError:
        try:
            res = await storage.store(data_type, raw_bytes, metadata=meta)
        except TypeError:
            res = await storage.store(content, data_type, filename=filename, description=description)
    return res if isinstance(res, str) else getattr(res, "reference", str(res))


def _split_sdf_records(sdf_text: str) -> list[str]:
    """Split SDF text into individual records while preserving blank molecule title lines."""
    records: list[str] = []
    cur: list[str] = []
    for line in sdf_text.splitlines():
        cur.append(line)
        if line.strip() == "$$$$":
            # Drop only empty separator lines before a record if it's purely blank, never line-1 title
            while cur and cur[0] == "" and len(cur) > 1 and cur[1] == "" and "M  END" not in "\n".join(cur[:3]):
                cur.pop(0)
            block = "\n".join(cur)
            if "M  END" in block:
                records.append(block)
            cur = []
    tail = "\n".join(cur)
    if tail.strip() and "M  END" in tail:
        records.append(tail.rstrip("\r\n") + "\n$$$$")
    return records


def _parse_sdf_tags(record: str) -> tuple[str, dict[str, str]]:
    lines = record.splitlines()
    title = lines[0].strip() if lines else ""
    tags: dict[str, str] = {}
    i = 0
    n = len(lines)
    while i < n:
        m = _SDF_TAG_RE.match(lines[i])
        if m:
            key = m.group(1).strip()
            i += 1
            vals: list[str] = []
            while i < n and lines[i].strip() != "" and lines[i].strip() != "$$$$":
                vals.append(lines[i].strip())
                i += 1
            tags[key] = "\n".join(vals)
        i += 1
    return title, tags


def _boltzmann_energy(energies: list[float]) -> float:
    """Boltzmann-averaged free energy: -RT * ln(mean(exp(-E_i / RT)))."""
    if not energies:
        return 0.0
    if len(energies) == 1:
        return energies[0]
    e_min = min(energies)
    weights = [math.exp(-(e - e_min) / RT_300K_KCAL_MOL) for e in energies]
    mean_w = sum(weights) / len(weights)
    return e_min - RT_300K_KCAL_MOL * math.log(max(mean_w, 1e-300))


def _boltzmann_weighted_average(values: list[float], energies: list[float]) -> float:
    """Boltzmann-weighted average of a score (e.g. CNN_VS) using conformer affinities."""
    if not values:
        return 0.0
    if len(values) == 1 or len(values) != len(energies):
        return sum(values) / len(values)
    e_min = min(energies)
    weights = [math.exp(-(e - e_min) / RT_300K_KCAL_MOL) for e in energies]
    total = sum(weights)
    if total <= 0:
        return sum(values) / len(values)
    return sum(v * w for v, w in zip(values, weights)) / total


def _build_gnina_scores_csv(rows: list[dict[str, Any]]) -> str:
    fieldnames = [
        "pose_index",
        "compound_id",
        "smiles",
        "cnn_vs",
        "cnn_score",
        "cnn_affinity",
        "cnn_variance",
        "minimized_affinity",
        "vina_affinity",
        "rmsd_from_input",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


def _extract_gnina_ledger_scores(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Build ``{smiles: {cnn_score, cnn_affinity, cnn_vs, cnn_variance}}`` for Candidate Ledger."""
    best_by_smiles: dict[str, dict[str, float]] = {}
    for row in rows:
        smi = (row.get("smiles") or "").strip()
        if not smi:
            continue
        scores: dict[str, float] = {}
        for key in ("cnn_score", "cnn_affinity", "cnn_vs", "cnn_variance"):
            val = row.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                scores[key] = float(val)
        if not scores:
            continue
        prev = best_by_smiles.get(smi)
        if prev is None or scores.get("cnn_vs", -1e9) > prev.get("cnn_vs", -1e9):
            best_by_smiles[smi] = scores
    return best_by_smiles


def _parse_library_smiles(text: str, ext: str) -> list[dict[str, str]]:
    """Parse SMILES + compound_id entries from CSV/TSV/SMI/SDF artifact text."""
    entries: list[dict[str, str]] = []
    lower_ext = (ext or "").lower().lstrip(".")
    if lower_ext == "sdf":
        for idx, rec in enumerate(_split_sdf_records(text)):
            title, tags = _parse_sdf_tags(rec)
            smi = (
                tags.get("canonical_smiles")
                or tags.get("smiles")
                or tags.get("SMILES")
                or ""
            ).strip()
            cid = tags.get("compound_id") or tags.get("ID") or title or f"cmpd_{idx}"
            if smi:
                entries.append({"compound_id": cid, "smiles": smi})
        return entries

    # CSV / TSV / SMI
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return entries
    delim = "\t" if ("\t" in lines[0] and "," not in lines[0]) else ","
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delim)
    if reader.fieldnames:
        lower_map = {f.strip().lower(): f for f in reader.fieldnames if f}
        smi_col = (
            lower_map.get("smiles")
            or lower_map.get("canonical_smiles")
            or lower_map.get("isomeric_smiles")
        )
        id_col = (
            lower_map.get("compound_id")
            or lower_map.get("id")
            or lower_map.get("name")
            or lower_map.get("compound")
        )
        if smi_col:
            for idx, row in enumerate(reader):
                smi = (row.get(smi_col) or "").strip()
                if not smi:
                    continue
                cid = (row.get(id_col) or "").strip() if id_col else f"cmpd_{idx}"
                entries.append({"compound_id": cid or f"cmpd_{idx}", "smiles": smi})
            return entries

    # Plain whitespace-delimited SMILES list
    for idx, line in enumerate(lines):
        parts = line.split()
        if parts:
            smi = parts[0].strip()
            cid = parts[1].strip() if len(parts) > 1 else f"cmpd_{idx}"
            entries.append({"compound_id": cid, "smiles": smi})
    return entries


class GninaRescoreTool(BackgroundTool):
    """CNN pose rescoring and local refinement via the GNINA microservice."""

    name = "gnina_rescore"
    description = (
        "Rescore (or locally minimize and rescore) docked ligand poses with GNINA 3D CNN "
        "ensembles, returning CNNscore (pose confidence), CNNaffinity (pKd), CNN_VS "
        "(CNNscore * CNNaffinity), and CNNvariance (ensemble epistemic uncertainty)."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 600.0
    job_type = "GninaRescore"

    @property
    def step_based(self) -> bool:
        return True

    @property
    def service_url(self) -> str:
        return gnina_service_url() or "http://gnina:8000"

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "receptor_ref": {
                            "type": "string",
                            "description": "Prepared receptor PDB/PDBQT artifact ref.",
                        },
                        "poses_ref": {
                            "type": "string",
                            "description": "Single- or multi-record SDF poses artifact ref.",
                        },
                        "cnn_model": {
                            "type": "string",
                            "enum": ["default", "crossdock_default2018", "dense", "fast"],
                            "default": "default",
                            "description": "GNINA CNN ensemble ('default' or 'fast' for large sets).",
                        },
                        "minimize": {
                            "type": "boolean",
                            "default": False,
                            "description": "Locally minimize poses (--minimize) before CNN scoring.",
                        },
                        "seed": {"type": "integer", "default": 42},
                        "top_k": {"type": "integer", "default": 20},
                    },
                    "required": ["receptor_ref", "poses_ref"],
                },
            },
        }

    async def _post_rescore(
        self,
        receptor_pdb: str,
        receptor_format: str,
        ligands_sdf: str,
        cnn_model: str,
        minimize: bool,
        seed: int,
    ) -> dict[str, Any]:
        payload = {
            "receptor_pdb": receptor_pdb,
            "receptor_format": receptor_format,
            "ligands_sdf": ligands_sdf,
            "cnn_model": cnn_model,
            "minimize": minimize,
            "seed": seed,
            "device": "auto",
        }
        return await self.post_json("/rescore", payload)

    async def _load_inputs(
        self, arguments: dict[str, Any], storage: Any
    ) -> tuple[str, str, list[str]]:
        receptor_ref = (arguments.get("receptor_ref") or "").strip()
        poses_ref = (arguments.get("poses_ref") or "").strip()
        if not receptor_ref or not poses_ref:
            raise BackgroundSubmitError("Both receptor_ref and poses_ref are required.")
        try:
            rec_text, rec_fmt_raw = await _retrieve_text(storage, receptor_ref)
            poses_text, _ = await _retrieve_text(storage, poses_ref)
        except (ArtifactNotFoundError, InvalidReferenceError) as exc:
            raise BackgroundSubmitError(str(exc)) from exc

        rec_fmt = "pdbqt" if rec_fmt_raw.lower() == "pdbqt" else "pdb"
        records = _split_sdf_records(poses_text)
        if not records:
            raise BackgroundSubmitError(f"Artifact {poses_ref} contains no valid SDF records.")
        return rec_text, rec_fmt, records

    async def submit(self, arguments: dict[str, Any]) -> SubmittedJob:
        storage = self._storage
        if storage is None:
            raise BackgroundSubmitError("Storage service is required for gnina_rescore.")

        _, rec_fmt, records = await self._load_inputs(arguments, storage)
        total = len(records)
        chunk_count = max(1, math.ceil(total / GNINA_RESCORE_CHUNK_SIZE))
        upstream_id = f"gnina_{uuid.uuid4().hex[:12]}"

        manifest = {
            "receptor_ref": arguments["receptor_ref"],
            "receptor_format": rec_fmt,
            "poses_ref": arguments["poses_ref"],
            "cnn_model": arguments.get("cnn_model", "default"),
            "minimize": bool(arguments.get("minimize", False)),
            "seed": int(arguments.get("seed", 42)),
            "top_k": int(arguments.get("top_k", 20)),
            "total_poses": total,
            "chunk_size": GNINA_RESCORE_CHUNK_SIZE,
            "chunk_count": chunk_count,
        }
        manifest_ref = await _store_text(
            storage,
            "json",
            json.dumps(manifest),
            filename=f"{upstream_id}_manifest.json",
            description="GNINA rescore job manifest",
        )
        return SubmittedJob(
            upstream_id=upstream_id,
            message=(
                f"Submitted GNINA rescoring ({manifest['cnn_model']}, "
                f"{'minimize' if manifest['minimize'] else 'score_only'}) for {total} pose(s) "
                f"in {chunk_count} chunk(s)."
            ),
            progress={
                "phase": "rescoring",
                "fraction": 0.0,
                "poses_done": 0,
                "total_poses": total,
            },
            result={
                "manifest_ref": manifest_ref,
                "shard_refs": [],
                "next_chunk": 0,
            },
        )

    async def step(self, job: dict[str, Any], storage: Any) -> JobStep:
        state = dict(job.get("result") or {})
        manifest_text, _ = await _retrieve_text(storage, state["manifest_ref"])
        manifest = json.loads(manifest_text)

        rec_text, _ = await _retrieve_text(storage, manifest["receptor_ref"])
        poses_text, _ = await _retrieve_text(storage, manifest["poses_ref"])
        records = _split_sdf_records(poses_text)

        chunk_idx = int(state.get("next_chunk", 0))
        chunk_size = int(manifest["chunk_size"])
        chunk_count = int(manifest["chunk_count"])
        shard_refs = list(state.get("shard_refs") or [])

        start = chunk_idx * chunk_size
        end = min(len(records), start + chunk_size)
        chunk_records = records[start:end]

        chunk_sdf = "\n".join(chunk_records) + "\n"
        resp = await self._post_rescore(
            rec_text,
            manifest["receptor_format"],
            chunk_sdf,
            manifest["cnn_model"],
            manifest["minimize"],
            manifest["seed"],
        )
        if not resp.get("success"):
            return JobStep(
                done=False,
                error=resp.get("error") or "GNINA /rescore chunk failed.",
            )

        # Attach original SMILES metadata onto parsed pose rows
        smiles_by_idx: list[str] = []
        for rec in chunk_records:
            _, tags = _parse_sdf_tags(rec)
            smiles_by_idx.append(
                (tags.get("canonical_smiles") or tags.get("smiles") or "").strip()
            )

        rows: list[dict[str, Any]] = []
        for pose in resp.get("poses") or []:
            local_idx = int(pose.get("pose_index", 0))
            rows.append(
                {
                    "pose_index": start + local_idx,
                    "compound_id": pose.get("compound_id") or pose.get("name") or f"pose_{start + local_idx}",
                    "smiles": smiles_by_idx[local_idx] if local_idx < len(smiles_by_idx) else "",
                    "cnn_score": pose.get("cnn_score"),
                    "cnn_affinity": pose.get("cnn_affinity"),
                    "cnn_vs": pose.get("cnn_vs"),
                    "cnn_variance": pose.get("cnn_variance"),
                    "minimized_affinity": pose.get("minimized_affinity"),
                    "vina_affinity": pose.get("vina_affinity"),
                    "rmsd_from_input": pose.get("rmsd_from_input"),
                }
            )

        shard_payload = {
            "rows": rows,
            "rescored_sdf": resp.get("rescored_sdf", ""),
            "gpu_accelerated": bool(resp.get("gpu_accelerated", False)),
            "warnings": resp.get("warnings") or [],
        }
        shard_ref = await _store_text(
            storage,
            "json",
            json.dumps(shard_payload),
            filename=f"{job.get('upstream_job_id', 'gnina')}_chunk_{chunk_idx}.json",
            description=f"GNINA rescore chunk {chunk_idx}",
        )
        shard_refs.append(shard_ref)
        next_chunk = chunk_idx + 1
        done = next_chunk >= chunk_count

        return JobStep(
            done=done,
            progress={
                "phase": "finalizing" if done else "rescoring",
                "fraction": round(min(1.0, next_chunk / max(1, chunk_count)), 3),
                "poses_done": end,
                "total_poses": len(records),
            },
            checkpoint={
                "shard_refs": shard_refs,
                "next_chunk": next_chunk,
            },
            warnings=[
                {"code": "gnina_warning", "message": w}
                for w in (resp.get("warnings") or [])
            ],
        )

    async def collect(
        self, job: dict[str, Any], storage: Any, poll: JobPoll
    ) -> dict[str, Any]:
        state = dict(job.get("result") or {})
        manifest_text, _ = await _retrieve_text(storage, state["manifest_ref"])
        manifest = json.loads(manifest_text)
        shard_refs = list(state.get("shard_refs") or [])

        all_rows: list[dict[str, Any]] = []
        sdf_parts: list[str] = []
        gpu_any = False
        warnings: list[str] = []

        for ref in shard_refs:
            shard_text, _ = await _retrieve_text(storage, ref)
            shard = json.loads(shard_text)
            all_rows.extend(shard.get("rows") or [])
            if shard.get("rescored_sdf"):
                sdf_parts.append(shard["rescored_sdf"].rstrip("\r\n"))
            gpu_any = gpu_any or bool(shard.get("gpu_accelerated"))
            warnings.extend(shard.get("warnings") or [])

        ranked = sorted(
            all_rows,
            key=lambda r: (
                r.get("cnn_vs") if r.get("cnn_vs") is not None else -1e9,
                r.get("cnn_affinity") if r.get("cnn_affinity") is not None else -1e9,
            ),
            reverse=True,
        )

        merged_sdf = "\n".join(sdf_parts) + ("\n" if sdf_parts else "")
        poses_ref = await _store_text(
            storage,
            "sdf",
            merged_sdf,
            filename="gnina_rescored_poses.sdf",
            description=f"GNINA ({manifest['cnn_model']}) rescored poses ({len(all_rows)})",
        )
        scores_csv = _build_gnina_scores_csv(ranked)
        scores_ref = await _store_text(
            storage,
            "csv",
            scores_csv,
            filename="gnina_scores.csv",
            description=f"GNINA ({manifest['cnn_model']}) pose scores ({len(all_rows)} poses)",
        )

        top_k = max(1, int(manifest.get("top_k", 20)))
        top_hits = ranked[:top_k]
        gnina_scores = _extract_gnina_ledger_scores(ranked)

        return {
            "poses_ref": poses_ref,
            "scores_ref": scores_ref,
            "receptor_ref": manifest["receptor_ref"],
            "cnn_model": manifest["cnn_model"],
            "minimized": manifest["minimize"],
            "total_poses": len(all_rows),
            "gpu_accelerated": gpu_any,
            "top_cnn_vs": top_hits[0].get("cnn_vs") if top_hits else None,
            "top_cnn_score": top_hits[0].get("cnn_score") if top_hits else None,
            "top_cnn_affinity": top_hits[0].get("cnn_affinity") if top_hits else None,
            "top_hits": top_hits,
            "gnina_scores": gnina_scores,
            "warnings": warnings,
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Synchronous fallback when no JobManager is attached."""
        storage = self._storage
        if storage is None:
            return ToolResult.error("Storage service is required for gnina_rescore.")
        try:
            sub = await self.submit(arguments)
        except BackgroundSubmitError as exc:
            return ToolResult.error(str(exc))

        job: dict[str, Any] = {
            "id": sub.upstream_id,
            "upstream_job_id": sub.upstream_id,
            "arguments": arguments,
            "result": dict(sub.result),
        }
        while True:
            step_res = await self.step(job, storage)
            if step_res.error:
                return ToolResult.error(step_res.error)
            job["result"].update(step_res.checkpoint)
            if step_res.done:
                break

        result = await self.collect(job, storage, JobPoll(status="completed"))
        top_lines = [
            f"  - {h['compound_id']}: CNN_VS={h.get('cnn_vs')}, "
            f"CNNscore={h.get('cnn_score')}, CNNaffinity={h.get('cnn_affinity')}, "
            f"CNNvar={h.get('cnn_variance')}, Vina={h.get('vina_affinity')}"
            for h in (result.get("top_hits") or [])[:10]
        ]
        summary = (
            f"GNINA rescored {result['total_poses']} pose(s) with model '{result['cnn_model']}' "
            f"({'minimized' if result['minimized'] else 'score_only'}, "
            f"{'GPU' if result['gpu_accelerated'] else 'CPU'}).\n"
            f"Artifacts: poses={result['poses_ref']}, scores={result['scores_ref']}\n"
            + ("Top hits by CNN_VS:\n" + "\n".join(top_lines) if top_lines else "")
        )
        return ToolResult.text(summary, metadata=result)


class EnsembleDockTool(BackgroundTool):
    """Multi-conformer and crystal altloc ensemble docking with optional GNINA rescoring."""

    name = "ensemble_dock"
    description = (
        "Dock ligands across an ensemble of receptor conformations (multiple PDB/MD "
        "snapshots or auto-extracted crystallographic pocket altlocs A/B), optionally "
        "rescore poses with GNINA CNNs, and aggregate scores via Boltzmann weighting or max."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 900.0
    job_type = "EnsembleDock"

    @property
    def step_based(self) -> bool:
        return True

    @property
    def service_url(self) -> str:
        return _vina_service_url()

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "receptor_refs": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of 2+ receptor PDB/PDBQT refs (crystal ensemble or MD snapshots).",
                        },
                        "receptor_ref": {
                            "type": "string",
                            "description": "Single crystal PDB ref; auto_altlocs=true extracts pocket A/B altlocs.",
                        },
                        "auto_altlocs": {"type": "boolean", "default": True},
                        "center_x": {"type": "number"},
                        "center_y": {"type": "number"},
                        "center_z": {"type": "number"},
                        "box_size": {"type": "number", "default": 22.0},
                        "library_ref": {"type": "string", "description": "CSV/TSV/SMI/SDF library ref."},
                        "ligand_smiles": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Ligand SMILES list (alternative to library_ref).",
                        },
                        "scoring": {"type": "string", "enum": ["vina", "vinardo", "ad4"], "default": "vina"},
                        "hydrate": {"type": "boolean", "default": False},
                        "num_modes": {
                            "type": "integer",
                            "default": 5,
                            "minimum": 1,
                            "maximum": 20,
                            "description": "Poses per ligand per conformer forwarded to GNINA rescoring (default 5 so CNN can rescue native poses ranked #2-#5 by Vina).",
                        },
                        "rescore_gnina": {"type": "boolean", "default": True},
                        "cnn_model": {
                            "type": "string",
                            "enum": ["default", "crossdock_default2018", "dense", "fast"],
                            "default": "default",
                        },
                        "aggregation": {"type": "string", "enum": ["boltzmann", "max"], "default": "boltzmann"},
                        "seed": {"type": "integer", "default": 42},
                    },
                    "required": ["center_x", "center_y", "center_z"],
                },
            },
        }

    async def _post_vina_library(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/dock-library", payload)

    async def _post_gnina_rescore(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = gnina_service_url()
        if not url:
            return {"success": False, "error": "GNINA_SERVICE_URL not configured"}
        import httpx

        async with httpx.AsyncClient(timeout=self.default_timeout) as client:
            resp = await client.post(f"{url.rstrip('/')}/rescore", json=payload)
            resp.raise_for_status()
            return resp.json()

    async def submit(self, arguments: dict[str, Any]) -> SubmittedJob:
        storage = self._storage
        if storage is None:
            raise BackgroundSubmitError("Storage service is required for ensemble_dock.")

        center = [
            float(arguments["center_x"]),
            float(arguments["center_y"]),
            float(arguments["center_z"]),
        ]
        # services/vina validates 5.0 <= size <= 30.0
        box_size = max(5.0, min(30.0, float(arguments.get("box_size", 22.0))))

        # 1. Resolve ligands and deduplicate compound IDs so no rows overwrite each other
        raw_ligands: list[dict[str, str]] = []
        if arguments.get("library_ref"):
            try:
                lib_text, lib_fmt = await _retrieve_text(storage, arguments["library_ref"])
            except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                raise BackgroundSubmitError(str(exc)) from exc
            raw_ligands = _parse_library_smiles(lib_text, lib_fmt or "csv")
        elif arguments.get("ligand_smiles"):
            raw_smis = arguments["ligand_smiles"]
            if isinstance(raw_smis, str):
                raw_smis = [raw_smis]
            for idx, smi in enumerate(raw_smis):
                if isinstance(smi, str) and smi.strip():
                    raw_ligands.append({"compound_id": f"lig_{idx}", "smiles": smi.strip()})
        if not raw_ligands:
            raise BackgroundSubmitError(
                "Supply either library_ref or non-empty ligand_smiles."
            )

        ligands: list[dict[str, str]] = []
        seen_ids: dict[str, int] = {}
        for lig in raw_ligands:
            base = (lig.get("compound_id") or "lig").strip()
            cnt = seen_ids.get(base, 0)
            seen_ids[base] = cnt + 1
            cid = base if cnt == 0 else f"{base}_{cnt + 1}"
            ligands.append({"compound_id": cid, "smiles": lig["smiles"]})

        # 2. Resolve receptor ensemble
        conformers: list[dict[str, Any]] = []
        explicit_refs = arguments.get("receptor_refs") or []
        if explicit_refs:
            for idx, ref in enumerate(explicit_refs):
                try:
                    _, rec_fmt = await _retrieve_text(storage, ref)
                except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                    raise BackgroundSubmitError(f"Receptor {ref}: {exc}") from exc
                conformers.append(
                    {
                        "label": f"conf_{idx}_{ref}",
                        "receptor_ref": ref,
                        "format": (rec_fmt or "pdb").lower(),
                        "altloc": None,
                        "affected_residues": [],
                    }
                )
        elif arguments.get("receptor_ref"):
            ref = arguments["receptor_ref"]
            try:
                rec_text, rec_fmt = await _retrieve_text(storage, ref)
            except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                raise BackgroundSubmitError(str(exc)) from exc

            if arguments.get("auto_altlocs", True):
                extracted = extract_altloc_ensemble(
                    rec_text, center=center, radius_a=max(8.0, box_size / 2.0)
                )
                for item in extracted:
                    stored_ref = await _store_text(
                        storage,
                        "pdb",
                        item["pdb_text"],
                        filename=f"ensemble_{item['label']}.pdb",
                        description=(
                            f"Receptor {item['label']} from {ref} "
                            f"(altloc residues: {', '.join(item['affected_residues']) or 'none'})"
                        ),
                    )
                    conformers.append(
                        {
                            "label": item["label"],
                            "receptor_ref": stored_ref,
                            "format": "pdb",
                            "altloc": item["altloc"],
                            "affected_residues": item["affected_residues"],
                            "mean_occupancy": item["mean_occupancy"],
                        }
                    )
            else:
                conformers.append(
                    {
                        "label": f"conf_0_{ref}",
                        "receptor_ref": ref,
                        "format": (rec_fmt or "pdb").lower(),
                        "altloc": None,
                        "affected_residues": [],
                    }
                )
        else:
            raise BackgroundSubmitError(
                "Supply either receptor_refs (list) or receptor_ref."
            )

        use_gnina = bool(arguments.get("rescore_gnina", True)) and bool(gnina_service_url())
        upstream_id = f"ensdock_{uuid.uuid4().hex[:12]}"
        num_modes = max(1, min(20, int(arguments.get("num_modes", 5))))
        manifest = {
            "conformers": conformers,
            "ligands": ligands,
            "center": center,
            "box_size": box_size,
            "scoring": arguments.get("scoring", "vina"),
            "hydrate": bool(arguments.get("hydrate", False)),
            "num_modes": num_modes,
            "rescore_gnina": use_gnina,
            "cnn_model": arguments.get("cnn_model", "default"),
            "aggregation": arguments.get("aggregation", "boltzmann"),
            "seed": int(arguments.get("seed", 42)),
        }
        manifest_ref = await _store_text(
            storage,
            "json",
            json.dumps(manifest),
            filename=f"{upstream_id}_manifest.json",
            description="Ensemble docking job manifest",
        )
        return SubmittedJob(
            upstream_id=upstream_id,
            message=(
                f"Submitted ensemble docking of {len(ligands)} ligand(s) across "
                f"{len(conformers)} receptor conformer(s)"
                f"{' with GNINA CNN rescoring' if use_gnina else ''}."
            ),
            progress={
                "phase": "docking_ensemble",
                "fraction": 0.0,
                "conformers_done": 0,
                "total_conformers": len(conformers),
                "total_compounds": len(ligands),
            },
            result={
                "manifest_ref": manifest_ref,
                "conformer_shard_refs": [],
                "next_conformer": 0,
            },
        )

    async def step(self, job: dict[str, Any], storage: Any) -> JobStep:
        state = dict(job.get("result") or {})
        manifest_text, _ = await _retrieve_text(storage, state["manifest_ref"])
        manifest = json.loads(manifest_text)
        conformers = manifest["conformers"]
        idx = int(state.get("next_conformer", 0))
        shard_refs = list(state.get("conformer_shard_refs") or [])

        conf = conformers[idx]
        rec_text, _ = await _retrieve_text(storage, conf["receptor_ref"])
        center = manifest["center"]
        box = max(5.0, min(30.0, float(manifest["box_size"])))

        # Chunk Vina /dock-library calls to <= 64 ligands per batch
        raw_results: list[dict[str, Any]] = []
        all_ligs = manifest["ligands"]
        for batch_start in range(0, len(all_ligs), VINA_LIBRARY_CHUNK_SIZE):
            batch = all_ligs[batch_start : batch_start + VINA_LIBRARY_CHUNK_SIZE]
            dock_payload = {
                "receptor_pdb": rec_text,
                "ligands": [
                    {"name": lig["compound_id"], "smiles": lig["smiles"]}
                    for lig in batch
                ],
                "center_x": center[0],
                "center_y": center[1],
                "center_z": center[2],
                "size_x": box,
                "size_y": box,
                "size_z": box,
                "scoring": manifest["scoring"],
                "hydrate": manifest["hydrate"],
                "num_modes": int(manifest.get("num_modes", 5)),
                "seed": manifest["seed"],
            }
            dock_resp = await self._post_vina_library(dock_payload)
            if not dock_resp.get("success", True) and not (dock_resp.get("results") or dock_resp.get("poses")):
                return JobStep(
                    done=False,
                    error=f"Vina docking failed on {conf['label']}: {dock_resp.get('error')}",
                )
            raw_results.extend(dock_resp.get("results") or dock_resp.get("poses") or [])

        # Normalize Vina results list (handles real Vina {best_affinity, poses:[{sdf}]} and flat mocks).
        # Collect up to num_modes poses per ligand so GNINA CNN can re-rank all top modes.
        by_cid: dict[str, dict[str, Any]] = {}
        lig_map = {l["compound_id"]: l["smiles"] for l in all_ligs}
        max_modes = int(manifest.get("num_modes", 5))

        sdf_for_gnina: list[str] = []
        sdf_meta: list[tuple[str, str, float]] = []  # (cid, pose_sdf, pose_vina_aff)
        for entry in raw_results:
            if not isinstance(entry, dict) or not entry.get("success", True):
                continue
            cid = str(entry.get("name") or entry.get("compound_id") or "")
            aff = entry.get("best_affinity")
            if aff is None:
                aff = entry.get("affinity_kcal_mol")
            if aff is None:
                aff = entry.get("affinity")

            pose_candidates: list[tuple[str, float]] = []
            if isinstance(entry.get("poses"), list) and entry["poses"]:
                for p in entry["poses"][:max_modes]:
                    if not isinstance(p, dict):
                        continue
                    p_sdf = p.get("sdf") or ""
                    p_aff = p.get("affinity_kcal_mol")
                    if p_aff is None:
                        p_aff = p.get("affinity")
                    if p_aff is None:
                        p_aff = aff
                    if p_sdf and p_aff is not None:
                        pose_candidates.append((p_sdf, float(p_aff)))
            if not pose_candidates:
                single_sdf = entry.get("pose_sdf") or entry.get("sdf") or ""
                if single_sdf and aff is not None:
                    pose_candidates.append((single_sdf, float(aff)))
            if not cid or (aff is None and not pose_candidates):
                continue
            best_vina_aff = float(aff if aff is not None else pose_candidates[0][1])
            best_pose_sdf = pose_candidates[0][0] if pose_candidates else ""
            by_cid[cid] = {
                "compound_id": cid,
                "smiles": entry.get("smiles") or lig_map.get(cid, ""),
                "conformer": conf["label"],
                "receptor_ref": conf["receptor_ref"],
                "affinity_kcal_mol": best_vina_aff,
                "pose_sdf": best_pose_sdf,
            }
            for p_sdf, p_aff in pose_candidates:
                cleaned = p_sdf.rstrip("\r\n")
                if not cleaned.endswith("$$$$"):
                    cleaned += "\n$$$$"
                sdf_for_gnina.append(cleaned)
                sdf_meta.append((cid, cleaned, p_aff))

        warnings: list[dict[str, str]] = []
        if manifest["rescore_gnina"] and sdf_for_gnina:
            chunk_size = max(1, int(GNINA_RESCORE_CHUNK_SIZE))
            for c_start in range(0, len(sdf_for_gnina), chunk_size):
                c_sdfs = sdf_for_gnina[c_start : c_start + chunk_size]
                c_meta = sdf_meta[c_start : c_start + chunk_size]
                try:
                    gnina_resp = await self._post_gnina_rescore(
                        {
                            "receptor_pdb": rec_text,
                            "receptor_format": "pdbqt" if conf["format"] == "pdbqt" else "pdb",
                            "ligands_sdf": "\n".join(c_sdfs) + "\n",
                            "cnn_model": manifest["cnn_model"],
                            "minimize": False,
                            "seed": manifest["seed"],
                            "device": "auto",
                        }
                    )
                    if gnina_resp.get("success"):
                        for gpose in gnina_resp.get("poses") or []:
                            pidx = int(gpose.get("pose_index", -1))
                            if 0 <= pidx < len(c_meta):
                                cid, p_sdf, p_aff = c_meta[pidx]
                                rec = by_cid.get(cid)
                                if rec is None:
                                    continue
                                new_vs = gpose.get("cnn_vs")
                                prev_vs = rec.get("cnn_vs")
                                if prev_vs is None or (
                                    new_vs is not None and float(new_vs) > float(prev_vs)
                                ):
                                    rec["cnn_score"] = gpose.get("cnn_score")
                                    rec["cnn_affinity"] = gpose.get("cnn_affinity")
                                    rec["cnn_vs"] = new_vs
                                    rec["cnn_variance"] = gpose.get("cnn_variance")
                                    rec["pose_sdf"] = p_sdf
                                    rec["affinity_kcal_mol"] = p_aff
                    else:
                        warnings.append(
                            {
                                "code": "gnina_rescore_skipped",
                                "message": f"GNINA rescore skipped on {conf['label']}: {gnina_resp.get('error')}",
                            }
                        )
                except Exception as exc:
                    warnings.append(
                        {
                            "code": "gnina_rescore_error",
                            "message": f"GNINA rescore error on {conf['label']}: {exc}",
                        }
                    )

        shard_ref = await _store_text(
            storage,
            "json",
            json.dumps({"conformer": conf, "records": list(by_cid.values())}),
            filename=f"{job.get('upstream_job_id', 'ens')}_conf_{idx}.json",
            description=f"Ensemble docking shard for {conf['label']}",
        )
        shard_refs.append(shard_ref)
        next_idx = idx + 1
        done = next_idx >= len(conformers)

        return JobStep(
            done=done,
            progress={
                "phase": "aggregating" if done else "docking_ensemble",
                "fraction": round(min(1.0, next_idx / max(1, len(conformers))), 3),
                "conformers_done": next_idx,
                "total_conformers": len(conformers),
                "total_compounds": len(manifest["ligands"]),
            },
            checkpoint={
                "conformer_shard_refs": shard_refs,
                "next_conformer": next_idx,
            },
            warnings=warnings,
        )

    async def collect(
        self, job: dict[str, Any], storage: Any, poll: JobPoll
    ) -> dict[str, Any]:
        state = dict(job.get("result") or {})
        manifest_text, _ = await _retrieve_text(storage, state["manifest_ref"])
        manifest = json.loads(manifest_text)
        agg_mode = manifest.get("aggregation", "boltzmann")

        per_ligand: dict[str, list[dict[str, Any]]] = {}
        for ref in state.get("conformer_shard_refs") or []:
            shard_text, _ = await _retrieve_text(storage, ref)
            shard = json.loads(shard_text)
            for rec in shard.get("records") or []:
                per_ligand.setdefault(rec["compound_id"], []).append(rec)

        summary_rows: list[dict[str, Any]] = []
        winning_sdfs: list[str] = []
        gnina_scores: dict[str, dict[str, float]] = {}

        for cid, conf_records in per_ligand.items():
            energies = [float(r["affinity_kcal_mol"]) for r in conf_records]
            boltz_e = round(_boltzmann_energy(energies), 4)
            best_e = round(min(energies), 4)
            spread_e = round(max(energies) - min(energies), 4) if len(energies) > 1 else 0.0
            agg_e = best_e if agg_mode == "max" else boltz_e

            cnn_recs = [r for r in conf_records if r.get("cnn_vs") is not None]
            agg_cnn_vs: Optional[float] = None
            agg_cnn_score: Optional[float] = None
            agg_cnn_aff: Optional[float] = None
            agg_cnn_var: Optional[float] = None

            if cnn_recs:
                c_energies = [float(r["affinity_kcal_mol"]) for r in cnn_recs]
                if agg_mode == "max":
                    winner = max(cnn_recs, key=lambda r: float(r["cnn_vs"]))
                    agg_cnn_vs = round(float(winner["cnn_vs"]), 5)
                    agg_cnn_score = round(float(winner["cnn_score"]), 5) if winner.get("cnn_score") is not None else None
                    agg_cnn_aff = round(float(winner["cnn_affinity"]), 5) if winner.get("cnn_affinity") is not None else None
                    agg_cnn_var = round(float(winner["cnn_variance"]), 5) if winner.get("cnn_variance") is not None else None
                else:
                    agg_cnn_vs = round(
                        _boltzmann_weighted_average([float(r["cnn_vs"]) for r in cnn_recs], c_energies), 5
                    )
                    if all(r.get("cnn_score") is not None for r in cnn_recs):
                        agg_cnn_score = round(
                            _boltzmann_weighted_average([float(r["cnn_score"]) for r in cnn_recs], c_energies), 5
                        )
                    if all(r.get("cnn_affinity") is not None for r in cnn_recs):
                        agg_cnn_aff = round(
                            _boltzmann_weighted_average([float(r["cnn_affinity"]) for r in cnn_recs], c_energies), 5
                        )
                    if all(r.get("cnn_variance") is not None for r in cnn_recs):
                        agg_cnn_var = round(
                            _boltzmann_weighted_average([float(r["cnn_variance"]) for r in cnn_recs], c_energies), 5
                        )
                    winner = max(cnn_recs, key=lambda r: float(r["cnn_vs"]))
            else:
                winner = min(conf_records, key=lambda r: float(r["affinity_kcal_mol"]))

            smi = winner.get("smiles") or conf_records[0].get("smiles") or ""
            row = {
                "compound": cid,
                "smiles": smi,
                "affinity_kcal_mol": agg_e,
                "boltzmann_affinity_kcal_mol": boltz_e,
                "best_affinity_kcal_mol": best_e,
                "conformer_spread_kcal": spread_e,
                "best_conformer": winner["conformer"],
                "conformers_docked": len(conf_records),
                "cnn_vs": agg_cnn_vs,
                "cnn_score": agg_cnn_score,
                "cnn_affinity": agg_cnn_aff,
                "cnn_variance": agg_cnn_var,
            }
            summary_rows.append(row)
            if winner.get("pose_sdf"):
                cleaned = winner["pose_sdf"].rstrip("\r\n")
                if not cleaned.endswith("$$$$"):
                    cleaned += "\n$$$$"
                winning_sdfs.append(cleaned)
            if smi and agg_cnn_vs is not None:
                entry_scores: dict[str, float] = {"cnn_vs": agg_cnn_vs}
                if agg_cnn_score is not None:
                    entry_scores["cnn_score"] = agg_cnn_score
                if agg_cnn_aff is not None:
                    entry_scores["cnn_affinity"] = agg_cnn_aff
                if agg_cnn_var is not None:
                    entry_scores["cnn_variance"] = agg_cnn_var
                gnina_scores[smi] = entry_scores

        # Rank by CNN_VS descending if GNINA ran, otherwise by aggregated affinity ascending
        has_cnn = any(r.get("cnn_vs") is not None for r in summary_rows)
        if has_cnn:
            summary_rows.sort(
                key=lambda r: (
                    -(r["cnn_vs"] if r["cnn_vs"] is not None else -1e9),
                    r["affinity_kcal_mol"],
                )
            )
        else:
            summary_rows.sort(key=lambda r: r["affinity_kcal_mol"])

        poses_ref = await _store_text(
            storage,
            "sdf",
            "\n".join(winning_sdfs) + ("\n" if winning_sdfs else ""),
            filename="ensemble_best_poses.sdf",
            description=f"Ensemble docking winning poses ({len(winning_sdfs)})",
        )
        csv_buf = io.StringIO()
        fieldnames = [
            "compound",
            "smiles",
            "affinity_kcal_mol",
            "boltzmann_affinity_kcal_mol",
            "best_affinity_kcal_mol",
            "conformer_spread_kcal",
            "best_conformer",
            "conformers_docked",
            "cnn_vs",
            "cnn_score",
            "cnn_affinity",
            "cnn_variance",
        ]
        writer = csv.DictWriter(csv_buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)
        scores_ref = await _store_text(
            storage,
            "csv",
            csv_buf.getvalue(),
            filename="ensemble_scores.csv",
            description=f"Ensemble docking scores across {len(manifest['conformers'])} conformers",
        )

        return {
            "poses_ref": poses_ref,
            "scores_ref": scores_ref,
            "conformers": [
                {
                    "label": c["label"],
                    "receptor_ref": c["receptor_ref"],
                    "altloc": c.get("altloc"),
                    "affected_residues": c.get("affected_residues") or [],
                }
                for c in manifest["conformers"]
            ],
            "aggregation": agg_mode,
            "rescore_gnina": has_cnn,
            "docked": len(summary_rows),
            "requested": len(manifest["ligands"]),
            "top_affinity_kcal_mol": summary_rows[0]["affinity_kcal_mol"] if summary_rows else None,
            "top_cnn_vs": summary_rows[0].get("cnn_vs") if summary_rows else None,
            "top_hits": summary_rows[:25],
            "gnina_scores": gnina_scores,
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Synchronous fallback when no JobManager is attached."""
        storage = self._storage
        if storage is None:
            return ToolResult.error("Storage service is required for ensemble_dock.")
        try:
            sub = await self.submit(arguments)
        except BackgroundSubmitError as exc:
            return ToolResult.error(str(exc))

        job: dict[str, Any] = {
            "id": sub.upstream_id,
            "upstream_job_id": sub.upstream_id,
            "arguments": arguments,
            "result": dict(sub.result),
        }
        while True:
            step_res = await self.step(job, storage)
            if step_res.error:
                return ToolResult.error(step_res.error)
            job["result"].update(step_res.checkpoint)
            if step_res.done:
                break

        result = await self.collect(job, storage, JobPoll(status="completed"))
        conf_labels = ", ".join(c["label"] for c in result["conformers"])
        top_lines = [
            f"  - {h['compound']}: E({result['aggregation']})={h['affinity_kcal_mol']:.2f} kcal/mol "
            f"(best={h['best_affinity_kcal_mol']:.2f} in {h['best_conformer']}, spread={h['conformer_spread_kcal']:.2f})"
            + (
                f", CNN_VS={h['cnn_vs']:.3f}"
                + (f" (score={h['cnn_score']:.3f})" if h.get("cnn_score") is not None else "")
                if h.get("cnn_vs") is not None
                else ""
            )
            for h in (result.get("top_hits") or [])[:10]
        ]
        summary = (
            f"Ensemble docked {result['docked']}/{result['requested']} compound(s) across "
            f"{len(result['conformers'])} conformer(s) [{conf_labels}] "
            f"(aggregation={result['aggregation']}, GNINA={'on' if result['rescore_gnina'] else 'off'}).\n"
            f"Artifacts: poses={result['poses_ref']}, scores={result['scores_ref']}\n"
            + ("Top hits:\n" + "\n".join(top_lines) if top_lines else "")
        )
        return ToolResult.text(summary, metadata=result)


class GninaDockTool(ContainerTool):
    """Full GNINA docking with 3D CNN scoring/refinement and optional autobox/flexres."""

    name = "gnina_dock"
    description = (
        "Run full GNINA molecular docking with 3D CNN scoring or refinement directly "
        "against a receptor PDB/PDBQT and ligand SDF. Supports explicit box coordinates "
        "or autobox around a reference co-crystal ligand (`autobox_ligand_ref`), plus "
        "optional flexible sidechains (`flex_residues`). Returns docked multi-pose SDF "
        "and per-pose CNNscore/CNNaffinity/CNN_VS/minimizedAffinity CSV."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 600.0

    @property
    def service_url(self) -> str:
        return gnina_service_url() or "http://gnina:8000"

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "receptor_ref": {
                            "type": "string",
                            "description": "Prepared receptor PDB or PDBQT artifact ref.",
                        },
                        "ligand_ref": {
                            "type": "string",
                            "description": "Ligand 3D SDF artifact ref to dock.",
                        },
                        "center_x": {"type": "number"},
                        "center_y": {"type": "number"},
                        "center_z": {"type": "number"},
                        "size_x": {"type": "number", "default": 20.0},
                        "size_y": {"type": "number", "default": 20.0},
                        "size_z": {"type": "number", "default": 20.0},
                        "autobox_ligand_ref": {
                            "type": "string",
                            "description": "Optional reference ligand SDF ref for automatic pocket boxing (--autobox_ligand).",
                        },
                        "autobox_add": {"type": "number", "default": 4.0},
                        "cnn_scoring": {
                            "type": "string",
                            "enum": ["rescore", "refinement", "all", "none"],
                            "default": "rescore",
                        },
                        "cnn_model": {
                            "type": "string",
                            "enum": ["default", "crossdock_default2018", "dense", "fast"],
                            "default": "default",
                        },
                        "exhaustiveness": {"type": "integer", "default": 8, "minimum": 1, "maximum": 64},
                        "num_modes": {"type": "integer", "default": 9, "minimum": 1, "maximum": 50},
                        "flex_residues": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional flexible receptor sidechains in GNINA chain:resnum syntax (e.g. ['A:257']).",
                        },
                        "seed": {"type": "integer", "default": 42},
                    },
                    "required": ["receptor_ref", "ligand_ref"],
                },
            },
        }

    async def _post_dock(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/dock", payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        storage = self._storage
        if storage is None:
            return ToolResult.error("Storage service is required for gnina_dock.")

        receptor_ref = (arguments.get("receptor_ref") or "").strip()
        ligand_ref = (arguments.get("ligand_ref") or "").strip()
        if not receptor_ref or not ligand_ref:
            return ToolResult.error("Both receptor_ref and ligand_ref are required.")

        has_box = all(arguments.get(k) is not None for k in ("center_x", "center_y", "center_z"))
        autobox_ref = (arguments.get("autobox_ligand_ref") or "").strip()
        if not has_box and not autobox_ref:
            return ToolResult.error(
                "Provide either (center_x, center_y, center_z) or autobox_ligand_ref."
            )

        try:
            rec_text, rec_fmt = await _retrieve_text(storage, receptor_ref)
            lig_text, _ = await _retrieve_text(storage, ligand_ref)
            autobox_text = None
            if autobox_ref:
                autobox_text, _ = await _retrieve_text(storage, autobox_ref)
        except (ArtifactNotFoundError, InvalidReferenceError) as exc:
            return ToolResult.error(str(exc))

        payload: dict[str, Any] = {
            "receptor_pdb": rec_text,
            "receptor_format": "pdbqt" if (rec_fmt or "").lower() == "pdbqt" else "pdb",
            "ligand_sdf": lig_text,
            "size_x": float(arguments.get("size_x", 20.0)),
            "size_y": float(arguments.get("size_y", 20.0)),
            "size_z": float(arguments.get("size_z", 20.0)),
            "cnn_model": arguments.get("cnn_model", "default"),
            "cnn_scoring": arguments.get("cnn_scoring", "rescore"),
            "exhaustiveness": int(arguments.get("exhaustiveness", 8)),
            "num_modes": int(arguments.get("num_modes", 9)),
            "seed": int(arguments.get("seed", 42)),
            "device": "auto",
        }
        if has_box:
            payload["center_x"] = float(arguments["center_x"])
            payload["center_y"] = float(arguments["center_y"])
            payload["center_z"] = float(arguments["center_z"])
        if autobox_text:
            payload["autobox_ligand_sdf"] = autobox_text
            payload["autobox_add"] = float(arguments.get("autobox_add", 4.0))
        if arguments.get("flex_residues"):
            payload["flex_residues"] = list(arguments["flex_residues"])

        try:
            resp = await self._post_dock(payload)
        except Exception as exc:
            logger.exception("gnina_dock request failed")
            return ToolResult.error(f"GNINA dock request failed: {exc}")

        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "GNINA docking failed.")

        poses = resp.get("poses") or []
        docked_sdf = resp.get("docked_sdf") or ""
        if not docked_sdf:
            return ToolResult.error("GNINA docking returned no docked SDF poses.")

        poses_ref = await _store_text(
            storage,
            "sdf",
            docked_sdf,
            filename="gnina_docked_poses.sdf",
            description=f"GNINA docked poses ({len(poses)} modes, cnn_scoring={payload['cnn_scoring']})",
            metadata={
                "source": "gnina_dock",
                "receptor_ref": receptor_ref,
                "ligand_ref": ligand_ref,
                "num_poses": len(poses),
                "cnn_scoring": payload["cnn_scoring"],
                "cnn_model": payload["cnn_model"],
                "gpu_accelerated": bool(resp.get("gpu_accelerated", False)),
            },
        )
        scores_csv = _build_gnina_scores_csv(poses)
        scores_ref = await _store_text(
            storage,
            "csv",
            scores_csv,
            filename="gnina_dock_scores.csv",
            description=f"GNINA docking pose scores ({len(poses)} modes)",
        )

        lines = [
            f"GNINA Docking Complete ({len(poses)} pose(s), cnn_scoring={payload['cnn_scoring']}, "
            f"model={payload['cnn_model']}, gpu={bool(resp.get('gpu_accelerated', False))}).",
            f"- Docked poses SDF: {poses_ref}",
            f"- Scores CSV: {scores_ref}",
        ]
        for i, p in enumerate(poses[:10], start=1):
            lines.append(
                f"  {i}. {p.get('name', f'pose_{i}')}: CNN_VS={p.get('cnn_vs')}, "
                f"CNNscore={p.get('cnn_score')}, CNNaffinity={p.get('cnn_affinity')}, "
                f"minimizedAffinity={p.get('minimized_affinity')}"
            )
        return ToolResult.data_reference(
            reference=poses_ref,
            data_type="sdf",
            message="\n".join(lines),
            metadata={
                "poses_ref": poses_ref,
                "scores_ref": scores_ref,
                "num_poses": len(poses),
                "poses": poses[:10],
                "gpu_accelerated": bool(resp.get("gpu_accelerated", False)),
            },
        )

