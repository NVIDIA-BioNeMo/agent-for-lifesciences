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

"""Open chemical space search (federated ZINC20/22 + PubChem PUG-REST + self-hosted local index) and 3D ESP-Sim.

Strictly excludes Enamine products (Enamine REAL, Enamine screening catalogs, etc.)
across both federated queries and self-hosted local indexes.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
import time
from typing import Any, Optional
from urllib.parse import quote

import httpx

from api.storage.service import ArtifactNotFoundError, InvalidReferenceError

from .base import BaseTool, ContainerTool, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)

EXCLUDED_VENDOR_TOKENS = ("enamine", "real space", "real-space", "enamine_real", "enamine-real")

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
CARTBLANCHE22_BASE = "https://cartblanche22.docking.org"
SMALLWORLD_BASE = "https://sw.docking.org"
ARTHOR_BASE = "https://arthor.docking.org"

_CATALOG_TTL_S = 3600.0
_SW_MAP_CACHE: tuple[float, Optional[str]] = (0.0, None)
_ARTHOR_TABLE_CACHE: dict[str, tuple[float, Optional[str]]] = {}


def _is_excluded_vendor(text: Optional[str]) -> bool:
    low = (text or "").lower()
    return any(tok in low for tok in EXCLUDED_VENDOR_TOKENS)


def _is_excluded_catalog_name(text: Optional[str]) -> bool:
    """Strict catalog-level exclusion for Enamine / REAL virtual catalogs."""
    low = (text or "").lower()
    if _is_excluded_vendor(low):
        return True
    # SmallWorld/Arthor name Enamine REAL catalogs e.g. 'REAL-Database-22Q1' or 'real_25Q2'
    tokens = [t for t in low.replace("-", "_").replace(".", "_").split("_") if t]
    return "real" in tokens or "enamine" in tokens


def _pick_smallworld_map(maps_payload: dict[str, Any]) -> Optional[str]:
    """Select the best available non-Enamine map key from SmallWorld /search/maps."""
    candidates: list[tuple[int, int, str]] = []
    for key, meta in maps_payload.items():
        if not isinstance(meta, dict):
            continue
        if not meta.get("enabled") or str(meta.get("status", "")).lower() != "available":
            continue
        name = str(meta.get("name") or "")
        if _is_excluded_catalog_name(key) or _is_excluded_catalog_name(name):
            continue
        low = f"{key} {name}".lower()
        entries = int(meta.get("numEntries") or 0)
        if "in-stock" in low or "in_stock" in low:
            prio = 0 if "old" not in low else 2
        elif "zinc20-forsale" in low or "zinc20_forsale" in low:
            prio = 1
        elif "mcule" in low and "stock" in low:
            prio = 2
        elif "zinc" in low:
            prio = 3
        else:
            prio = 4
        candidates.append((prio, -entries, key))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][2]


def _pick_arthor_table(tables_payload: list[Any], idx_type: str) -> Optional[str]:
    """Select the best non-Enamine table from Arthor /dt/data supporting idx_type ('SIM'|'SUB')."""
    candidates: list[tuple[int, int, str]] = []
    for row in tables_payload:
        if not isinstance(row, dict):
            continue
        name = str(row.get("displayName") or "").strip()
        if not name or _is_excluded_catalog_name(name):
            continue
        idx_types = [str(t).upper() for t in (row.get("idxTypes") or [])]
        if idx_type.upper() not in idx_types:
            continue
        low = name.lower()
        server_prio = int(row.get("priority") or 999)
        if "in-stock" in low or "in_stock" in low:
            prio = 0
        elif "zinc20-forsale" in low or "zinc-20-forsale" in low:
            prio = 1
        elif "zinc" in low and "all" in low:
            prio = 2
        elif "mcule" in low and "stock" in low:
            prio = 3
        elif "zinc" in low:
            prio = 4
        else:
            prio = 5
        candidates.append((prio, server_prio, name))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][2]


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


def _parse_candidates_from_text(text: str, ref: str) -> list[dict[str, Any]]:
    """Extract candidates from SDF/MOL, CSV, JSON, or SMILES artifact text without corrupting untitled SDF headers."""
    low = (ref or "").lower()
    if low.startswith(("sdf_", "mol_")) or "$$$$" in text or "V2000" in text or "V3000" in text:
        raw_parts = text.split("$$$$")
        out = []
        for i, part in enumerate(raw_parts):
            # Preserve blank molecule title line (line 1) in MDL SDF/MOL blocks; only strip the separator newline
            blk = part.lstrip("\r\n") if part.startswith("\n") and "\n\n" not in part[:2] else part
            if blk.startswith("\r\n"):
                blk = blk[2:]
            elif blk.startswith("\n") and not blk.startswith("\n\n"):
                blk = blk[1:]
            blk = blk.rstrip("\r\n")
            if not blk.strip() or "M  END" not in blk:
                continue
            first = blk.splitlines()[0].strip() if blk.splitlines() else f"pose_{i + 1}"
            out.append({"id": first or f"pose_{i + 1}", "sdf": blk + "\n$$$$\n"})
        return out
    if low.startswith("json_") or text.lstrip().startswith(("[", "{")):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, (list, dict)):
            items = parsed if isinstance(parsed, list) else parsed.get("hits") or parsed.get("compounds") or parsed.get("candidates") or []
            return [
                {"id": str(it.get("id") or it.get("compound_id") or f"cmpd_{i+1}"), "smiles": it.get("smiles") or it.get("canonical_smiles", "")}
                for i, it in enumerate(items)
                if isinstance(it, dict) and (it.get("smiles") or it.get("canonical_smiles"))
            ]
    if low.startswith("csv_") or "," in (text.splitlines()[0] if text.splitlines() else ""):
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames:
            lower_map = {k.lower(): k for k in reader.fieldnames}
            smi_k = lower_map.get("smiles") or lower_map.get("canonical_smiles")
            id_k = lower_map.get("id") or lower_map.get("compound_id") or lower_map.get("zinc_id") or lower_map.get("name")
            if smi_k:
                out = []
                for i, row in enumerate(reader):
                    smi = (row.get(smi_k) or "").strip()
                    cid = (row.get(id_k) or f"row_{i + 1}") if id_k else f"row_{i + 1}"
                    if smi:
                        out.append({"id": cid, "smiles": smi})
                return out
    # Plain SMILES lines
    out = []
    for i, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        out.append({"id": parts[1] if len(parts) > 1 else f"smi_{i + 1}", "smiles": parts[0]})
    return out


class EspsimScoreTool(ContainerTool):
    """Score candidate molecules against a 3D reference by analytical Shape + Electrostatic Potential similarity (ESP-Sim)."""

    name = "espsim_score"
    description = (
        "Compute 3D steric shape + analytical electrostatic potential similarity (ESP-Sim, "
        "Carbo or Tanimoto metric with MMFF94/Gasteiger partial charges) between a reference "
        "ligand (3D SDF or SMILES) and candidate molecules or docked poses for scaffold hopping "
        "and bioisostere prioritization."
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
                        "reference_ref": {"type": "string", "description": "Reference 3D SDF or SMILES artifact ref."},
                        "reference_smiles": {"type": "string", "description": "Alternative raw reference SMILES."},
                        "candidates_ref": {"type": "string", "description": "Candidate library artifact ref (SDF, CSV, JSON, or SMILES)."},
                        "candidates": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"id": {"type": "string"}, "smiles": {"type": "string"}},
                                "required": ["smiles"],
                            },
                            "description": "Alternative inline list of {'id', 'smiles'} candidate records.",
                        },
                        "candidate_smiles": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Alternative list of candidate SMILES strings.",
                        },
                        "charge_method": {"type": "string", "enum": ["mmff94", "gasteiger"], "default": "mmff94"},
                        "metric": {"type": "string", "enum": ["carbo", "tanimoto"], "default": "carbo"},
                        "align": {"type": "string", "enum": ["crippen", "mmff", "none"], "default": "crippen"},
                        "shape_weight": {"type": "number", "default": 0.5},
                        "esp_weight": {"type": "number", "default": 0.5},
                        "num_confs": {"type": "integer", "default": 10},
                        "save_aligned_sdf": {"type": "boolean", "default": True},
                    },
                },
            },
        }

    async def _post_espsim(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/espsim", payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        storage = self._storage
        if arguments.get("reference_ref"):
            if storage is None:
                return ToolResult.error("Storage service is required to read reference_ref.")
            try:
                reference = await _read_text(storage, arguments["reference_ref"])
            except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                return ToolResult.error(f"Could not read reference_ref: {exc}")
        elif arguments.get("reference_smiles"):
            reference = str(arguments["reference_smiles"]).strip()
        else:
            return ToolResult.error("Provide reference_ref or reference_smiles.")

        candidates: list[dict[str, Any]] = []
        if arguments.get("candidates_ref"):
            if storage is None:
                return ToolResult.error("Storage service is required to read candidates_ref.")
            try:
                cand_text = await _read_text(storage, arguments["candidates_ref"])
                candidates = _parse_candidates_from_text(cand_text, arguments["candidates_ref"])
            except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                return ToolResult.error(f"Could not read candidates_ref: {exc}")
        elif arguments.get("candidates"):
            candidates = [
                {
                    "id": str(c.get("id") or c.get("compound_id") or f"cand_{i + 1}"),
                    "smiles": str(c.get("smiles") or "").strip(),
                }
                for i, c in enumerate(arguments["candidates"])
                if isinstance(c, dict) and str(c.get("smiles") or "").strip()
            ]
        elif arguments.get("candidate_smiles"):
            candidates = [
                {"id": f"cand_{i + 1}", "smiles": str(s).strip()}
                for i, s in enumerate(arguments["candidate_smiles"])
                if str(s).strip()
            ]
        if not candidates:
            return ToolResult.error("No candidates supplied (use candidates_ref, candidates, or candidate_smiles).")

        save_sdf = bool(arguments.get("save_aligned_sdf", True))
        resp = await self._post_espsim(
            {
                "reference": reference,
                "candidates": candidates,
                "charge_method": arguments.get("charge_method", "mmff94"),
                "metric": arguments.get("metric", "carbo"),
                "align": arguments.get("align", "crippen"),
                "shape_weight": float(arguments.get("shape_weight", 0.5)),
                "esp_weight": float(arguments.get("esp_weight", 0.5)),
                "num_confs": int(arguments.get("num_confs", 10)),
                "include_aligned_sdf": save_sdf,
            }
        )
        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "ESP-Sim scoring failed.")

        results = resp.get("results") or []
        sdf_ref: Optional[str] = None
        report_ref: Optional[str] = None
        if storage is not None:
            if save_sdf and any(r.get("aligned_sdf") for r in results):
                sdf_parts = []
                for r in results:
                    blk = (r.get("aligned_sdf") or "").rstrip("\r\n")
                    if not blk:
                        continue
                    if not blk.endswith("$$$$"):
                        blk = blk + "\n$$$$"
                    sdf_parts.append(blk)
                sdf_blob = "\n".join(sdf_parts) + "\n"
                sdf_ref = await _store_artifact(
                    storage,
                    "sdf",
                    sdf_blob,
                    {"filename": "espsim_aligned.sdf", "description": f"ESP-Sim aligned 3D poses ({len(results)})"},
                )
            clean_results = [{k: v for k, v in r.items() if k != "aligned_sdf"} for r in results]
            report_ref = await _store_artifact(
                storage,
                "json",
                json.dumps({**resp, "results": clean_results}, indent=2),
                {"filename": "espsim_scores.json", "description": f"ESP-Sim rankings ({len(results)} candidates)"},
            )
        else:
            clean_results = [{k: v for k, v in r.items() if k != "aligned_sdf"} for r in results]

        lines = [
            f"  {i + 1}. {r['id']}: combined={r['combined_sim']:.3f} "
            f"(shape={r['shape_sim']:.3f}, ESP={r['esp_sim']:.3f}) | {r['smiles']}"
            for i, r in enumerate(clean_results[:15])
        ]
        summary = (
            f"ESP-Sim ({resp['metric']}, charges={resp['reference_charge_method']}, align={resp['align']}) "
            f"scored {len(clean_results)} candidate(s)."
            + (f" Artifacts: scores={report_ref}" if report_ref else "")
            + (f", aligned_sdf={sdf_ref}" if sdf_ref else "")
            + ("\nTop bioisosteres:\n" + "\n".join(lines) if lines else "")
        )
        return ToolResult.text(
            summary,
            metadata={"results": clean_results, "report_ref": report_ref, "aligned_sdf_ref": sdf_ref},
        )


class SearchZincPubchemTool(BaseTool):
    """Federated open chemical space search over PubChem PUG-REST (2D/3D/substructure + vendors) and ZINC20/22 (non-Enamine catalogs)."""

    @property
    def name(self) -> str:
        return "search_zinc_pubchem"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.OUTPUT_STORES

    @property
    def is_async(self) -> bool:
        return False

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Search open purchasable chemical space via federated PubChem PUG-REST "
                    "(fastsimilarity_2d, fastsimilarity_3d, fastsubstructure, with optional "
                    "Chemical Vendors filter) and ZINC20/ZINC22 (CartBlanche22, SmallWorld, "
                    "Arthor). Strictly excludes Enamine catalogs."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query_smiles": {"type": "string", "description": "Query SMILES (or SMARTS for substructure mode)."},
                        "mode": {
                            "type": "string",
                            "enum": ["similarity_2d", "similarity_3d", "substructure"],
                            "default": "similarity_2d",
                        },
                        "sources": {
                            "type": "array",
                            "items": {"type": "string", "enum": ["pubchem", "zinc22", "smallworld", "arthor"]},
                            "default": ["pubchem", "zinc22"],
                        },
                        "threshold": {"type": "number", "default": 0.80, "description": "2D Tanimoto floor (0-1)."},
                        "max_hits": {"type": "integer", "default": 50, "minimum": 1, "maximum": 200},
                        "vendors_only": {"type": "boolean", "default": True, "description": "Prefer compounds with known non-Enamine commercial vendors."},
                    },
                    "required": ["query_smiles"],
                },
            },
        }

    async def _query_pubchem(
        self,
        client: httpx.AsyncClient,
        smiles: str,
        mode: str,
        threshold: float,
        max_hits: int,
        vendors_only: bool,
    ) -> list[dict[str, Any]]:
        async def _req(method: str, url: str, **kwargs: Any) -> Optional[httpx.Response]:
            for attempt in range(3):
                r = await client.request(method, url, **kwargs)
                if r.status_code in (429, 503):
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                return r
            return r

        # Use POST form body so SMILES/SMARTS containing '/', '\', '#', '?' never break URL path parsing.
        if mode == "similarity_3d":
            url = f"{PUBCHEM_BASE}/compound/fastsimilarity_3d/smiles/cids/JSON?MaxRecords={max_hits}"
            form = {"smiles": smiles}
        elif mode == "substructure":
            # Detect SMARTS-specific syntax so queries with '[#7]', 'a', or recursive patterns work.
            is_smarts = any(tok in smiles for tok in ("[#", ";", ",", "!", "~", "&", "$("))
            if is_smarts:
                url = f"{PUBCHEM_BASE}/compound/fastsubstructure/smarts/cids/JSON?MaxRecords={max_hits}"
                form = {"smarts": smiles}
            else:
                url = f"{PUBCHEM_BASE}/compound/fastsubstructure/smiles/cids/JSON?MaxRecords={max_hits}"
                form = {"smiles": smiles}
        else:
            pct = max(50, min(100, int(round(threshold * 100))))
            url = f"{PUBCHEM_BASE}/compound/fastsimilarity_2d/smiles/cids/JSON?Threshold={pct}&MaxRecords={max_hits}"
            form = {"smiles": smiles}

        r = await _req("POST", url, data=form)
        if r is None:
            raise RuntimeError("PubChem request returned no response")
        # Handle PubChem async 202 ListKey responses
        if r.status_code == 202:
            list_key = (r.json().get("Waiting") or {}).get("ListKey")
            if not list_key:
                raise RuntimeError("PubChem 202 response missing Waiting.ListKey")
            poll_url = f"{PUBCHEM_BASE}/compound/listkey/{list_key}/cids/JSON"
            for _ in range(10):
                await asyncio.sleep(1.0)
                r = await _req("GET", poll_url)
                if r is None or r.status_code != 202:
                    break
        if r is None:
            raise RuntimeError("PubChem polling returned no response")
        if r.status_code == 404:
            # PubChem PUG-REST returns HTTP 404 ("PUGREST.NotFound") for genuine zero-hit queries.
            return []
        if r.status_code != 200:
            raise RuntimeError(f"PubChem HTTP {r.status_code}: {r.text[:120].strip()}")
        cids = (r.json().get("IdentifierList") or {}).get("CID") or []
        cids = cids[:max_hits]
        if not cids:
            return []

        cid_str = ",".join(str(c) for c in cids)
        prop_url = (
            f"{PUBCHEM_BASE}/compound/cid/property/"
            "SMILES,IsomericSMILES,CanonicalSMILES,ConnectivitySMILES,MolecularWeight,XLogP,TPSA,HBondDonorCount,HBondAcceptorCount/JSON"
        )
        pr = await _req("POST", prop_url, data={"cid": cid_str})
        props = (pr.json().get("PropertyTable") or {}).get("Properties") or [] if (pr is not None and pr.status_code == 200) else []

        vendor_cids: Optional[set[int]] = None
        if vendors_only and cids:
            # Query PubChem Chemical Vendors xref presence for batch
            try:
                xr = await _req("POST", f"{PUBCHEM_BASE}/compound/cid/xrefs/SourceName/JSON", data={"cid": cid_str})
                if xr is not None and xr.status_code == 200:
                    vendor_cids = set()
                    for entry in (xr.json().get("InformationList") or {}).get("Information") or []:
                        sources = [s for s in (entry.get("SourceName") or []) if not _is_excluded_vendor(s)]
                        if sources:
                            vendor_cids.add(int(entry["CID"]))
            except Exception:
                vendor_cids = None

        hits: list[dict[str, Any]] = []
        for p in props:
            cid = int(p.get("CID", 0))
            if vendor_cids is not None and cid not in vendor_cids:
                continue
            smi = p.get("SMILES") or p.get("IsomericSMILES") or p.get("CanonicalSMILES") or p.get("ConnectivitySMILES") or ""
            if not smi:
                continue
            hits.append(
                {
                    "id": f"CID_{cid}",
                    "smiles": smi,
                    "source": "pubchem",
                    "catalog": "PubChem_Open_Vendors" if vendors_only else "PubChem",
                    "mw": p.get("MolecularWeight"),
                    "logp": p.get("XLogP"),
                    "tpsa": p.get("TPSA"),
                    "hbd": p.get("HBondDonorCount"),
                    "hba": p.get("HBondAcceptorCount"),
                }
            )
        return hits

    async def _query_zinc22(
        self,
        client: httpx.AsyncClient,
        smiles: str,
        max_hits: int,
    ) -> list[dict[str, Any]]:
        url = f"{CARTBLANCHE22_BASE}/smiles.json?smiles={quote(smiles, safe='')}&count={max_hits}"
        r = await client.get(url)
        if r.status_code != 200:
            raise RuntimeError(f"CartBlanche22 HTTP {r.status_code}: {r.text[:120].strip()}")
        ct = (r.headers.get("content-type") or "").lower()
        body_head = r.text.lstrip()[:32].lower()
        if "text/html" in ct or body_head.startswith("<!doctype") or body_head.startswith("<html"):
            raise RuntimeError("CartBlanche22 returned HTML SPA fallback instead of JSON API response")
        data = r.json()
        if isinstance(data, dict) and data.get("task"):
            # CartBlanche22 returns an async Celery task UUID; poll /search/result/<task>
            task_id = str(data["task"])
            poll_url = f"{CARTBLANCHE22_BASE}/search/result/{quote(task_id, safe='')}"
            poll_data: Any = None
            for attempt in range(6):
                await asyncio.sleep(0.5 * (attempt + 1))
                pr = await client.get(poll_url)
                if pr.status_code != 200:
                    raise RuntimeError(f"CartBlanche22 poll HTTP {pr.status_code}")
                pct = (pr.headers.get("content-type") or "").lower()
                if "text/html" in pct or pr.text.lstrip()[:16].lower().startswith("<!doctype"):
                    raise RuntimeError("CartBlanche22 result endpoint returned HTML")
                poll_data = pr.json()
                status = str((poll_data or {}).get("status") or "").upper()
                if status not in ("PENDING", "STARTED", "RETRY"):
                    break
            if not isinstance(poll_data, dict):
                raise RuntimeError("CartBlanche22 polling yielded invalid JSON")
            if str(poll_data.get("status") or "").upper() == "FAILURE":
                raise RuntimeError("CartBlanche22 search task failed")
            result_obj = poll_data.get("result") or {}
            rows = (
                result_obj.get("zinc22")
                or result_obj.get("results")
                or result_obj.get("substances")
                or []
            )
        else:
            if isinstance(data, dict) and (data.get("error") or (isinstance(data.get("code"), int) and data["code"] >= 400)):
                raise RuntimeError(f"CartBlanche22 error: {data.get('error') or data.get('message') or data}")
            rows = data if isinstance(data, list) else data.get("results") or data.get("substances") or []
        hits: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            # Fail closed on Enamine/REAL catalogs if any catalog or supplier field mentions them
            raw_cat = row.get("catalog") or row.get("catalogs") or row.get("supplier") or row.get("suppliers")
            if raw_cat is None:
                continue  # unknown vendor provenance -> fail closed to avoid accidental Enamine REAL leakage
            cat = str(raw_cat)
            if _is_excluded_vendor(cat) or _is_excluded_vendor(str(row.get("zinc_id") or row.get("id") or "")):
                continue
            smi = row.get("smiles") or ""
            zid = row.get("zinc_id") or row.get("id") or ""
            if smi:
                hits.append(
                    {
                        "id": str(zid or f"ZINC22_{len(hits) + 1}"),
                        "smiles": smi,
                        "source": "zinc22",
                        "catalog": cat,
                        "mw": row.get("mwt") or row.get("mw"),
                        "logp": row.get("logp"),
                    }
                )
            if len(hits) >= max_hits:
                break
        return hits

    async def _discover_smallworld_map(self, client: httpx.AsyncClient) -> str:
        global _SW_MAP_CACHE
        now = time.monotonic()
        cached_ts, cached_map = _SW_MAP_CACHE
        if cached_map and (now - cached_ts) < _CATALOG_TTL_S:
            return cached_map
        mr = await client.get(f"{SMALLWORLD_BASE}/search/maps")
        if mr.status_code != 200:
            raise RuntimeError(f"SmallWorld /search/maps HTTP {mr.status_code}")
        payload = mr.json()
        if not isinstance(payload, dict):
            raise RuntimeError("SmallWorld /search/maps returned non-object JSON")
        chosen = _pick_smallworld_map(payload)
        if not chosen:
            raise RuntimeError("No available non-Enamine SmallWorld maps discovered")
        _SW_MAP_CACHE = (now, chosen)
        return chosen

    async def _query_smallworld(
        self,
        client: httpx.AsyncClient,
        smiles: str,
        max_hits: int,
    ) -> list[dict[str, Any]]:
        # Dynamically discover an active non-Enamine SmallWorld map (never hardcode stale quarterly names)
        db_name = await self._discover_smallworld_map(client)
        url = (
            f"{SMALLWORLD_BASE}/search/view?smi={quote(smiles, safe='')}"
            f"&db={quote(db_name, safe='')}&dist=4&length={max_hits}"
        )
        r = await client.get(url)
        if r.status_code != 200:
            raise RuntimeError(f"SmallWorld HTTP {r.status_code} (db={db_name}): {r.text[:120].strip()}")
        data = r.json()
        if isinstance(data, dict) and (
            data.get("error")
            or (isinstance(data.get("code"), int) and data["code"] >= 400)
        ):
            raise RuntimeError(
                f"SmallWorld API error (db={db_name}): {data.get('error') or data.get('message') or data}"
            )
        rows = data.get("data") or []
        hits: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, list) or not row:
                continue
            first = row[0] if isinstance(row[0], dict) else {}
            # Prefer hitSmiles (result molecule), NOT qrySmiles (query input echo).
            # SmallWorld often formats hitSmiles as "<SMILES> <id>".
            raw_smi = str(first.get("hitSmiles") or first.get("smiles") or "").strip()
            smi = raw_smi.split()[0] if raw_smi else ""
            cid = first.get("id") or (raw_smi.split()[1] if len(raw_smi.split()) > 1 else f"SW_{len(hits) + 1}")
            cat = str(first.get("db") or first.get("catalog") or db_name)
            if _is_excluded_catalog_name(cat) or _is_excluded_vendor(str(cid)) or not smi:
                continue
            hits.append({"id": str(cid), "smiles": smi, "source": "smallworld", "catalog": cat})
            if len(hits) >= max_hits:
                break
        return hits

    async def _discover_arthor_table(self, client: httpx.AsyncClient, idx_type: str) -> str:
        now = time.monotonic()
        cached = _ARTHOR_TABLE_CACHE.get(idx_type)
        if cached and cached[1] and (now - cached[0]) < _CATALOG_TTL_S:
            return cached[1]
        tr = await client.get(f"{ARTHOR_BASE}/dt/data")
        if tr.status_code != 200:
            raise RuntimeError(f"Arthor /dt/data HTTP {tr.status_code}")
        payload = tr.json()
        if not isinstance(payload, list):
            raise RuntimeError("Arthor /dt/data returned non-list JSON")
        chosen = _pick_arthor_table(payload, idx_type)
        if not chosen:
            raise RuntimeError(f"No non-Enamine Arthor table discovered for {idx_type}")
        _ARTHOR_TABLE_CACHE[idx_type] = (now, chosen)
        return chosen

    async def _query_arthor(
        self,
        client: httpx.AsyncClient,
        smiles: str,
        mode: str,
        max_hits: int,
    ) -> list[dict[str, Any]]:
        qtype = "Substructure" if mode == "substructure" else "Similarity"
        idx_type = "SUB" if mode == "substructure" else "SIM"
        table_name = await self._discover_arthor_table(client, idx_type)
        url = (
            f"{ARTHOR_BASE}/dt/{quote(table_name, safe='')}/search"
            f"?query={quote(smiles, safe='')}&type={qtype}&length={max_hits}"
        )
        r = await client.get(url)
        if r.status_code != 200:
            raise RuntimeError(f"Arthor HTTP {r.status_code} (table={table_name}): {r.text[:120].strip()}")
        data = r.json()
        if isinstance(data, dict) and (
            data.get("error")
            or (isinstance(data.get("code"), int) and data["code"] >= 400)
        ):
            raise RuntimeError(
                f"Arthor API error (table={table_name}): {data.get('error') or data.get('message') or data}"
            )
        rows = data.get("data") or []
        header = [str(h).lower() for h in (data.get("header") or [])]
        smi_col = next((i for i, h in enumerate(header) if h == "smiles"), None)
        id_col = next((i for i, h in enumerate(header) if h in ("identifier", "id", "zinc_id")), None)
        src_col = next((i for i, h in enumerate(header) if "source" in h or "catalog" in h), None)

        hits: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, list) or len(row) < 2:
                continue
            if smi_col is not None and id_col is not None and max(smi_col, id_col) < len(row):
                smi = str(row[smi_col]).strip()
                cid = str(row[id_col]).strip()
                cat = str(row[src_col]).strip() if (src_col is not None and src_col < len(row)) else table_name
            elif len(row) >= 4 and isinstance(row[0], int) and isinstance(row[1], int):
                # Standard Arthor row: [rank, index, SMILES, Identifier, source, score]
                smi, cid = str(row[2]).strip(), str(row[3]).strip()
                cat = str(row[4]).strip() if len(row) > 4 else table_name
            else:
                smi, cid = str(row[0]).strip(), str(row[1]).strip()
                cat = str(row[2]).strip() if len(row) > 2 else table_name
            if _is_excluded_catalog_name(cat) or _is_excluded_vendor(cid) or not smi:
                continue
            hits.append({"id": cid, "smiles": smi, "source": "arthor", "catalog": cat})
            if len(hits) >= max_hits:
                break
        return hits

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        query = (arguments.get("query_smiles") or "").strip()
        if not query:
            return ToolResult.error("query_smiles is required.")
        mode = arguments.get("mode", "similarity_2d")
        sources = [s.lower() for s in (arguments.get("sources") or ["pubchem", "zinc22"])]
        threshold = float(arguments.get("threshold", 0.80))
        max_hits = int(arguments.get("max_hits", 50))
        vendors_only = bool(arguments.get("vendors_only", True))

        source_status: dict[str, str] = {}
        per_source_hits: list[list[dict[str, Any]]] = []

        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            async def _run_source(src: str) -> tuple[str, list[dict[str, Any]], Optional[str]]:
                try:
                    if src == "pubchem":
                        return src, await self._query_pubchem(client, query, mode, threshold, max_hits, vendors_only), None
                    if src == "zinc22":
                        return src, await self._query_zinc22(client, query, max_hits), None
                    if src == "smallworld":
                        return src, await self._query_smallworld(client, query, max_hits), None
                    if src == "arthor":
                        return src, await self._query_arthor(client, query, mode, max_hits), None
                    return src, [], f"Unknown source '{src}'"
                except Exception as exc:
                    return src, [], str(exc)

            outcomes = await asyncio.gather(*(_run_source(s) for s in sources))
            for src, hits, err in outcomes:
                if err:
                    source_status[src] = f"error ({err[:120]})"
                else:
                    source_status[src] = f"{len(hits)} hit(s)"
                    if hits:
                        per_source_hits.append(hits)

        # Round-robin interleave across sources so earlier sources never crowd out later ones
        raw_hits: list[dict[str, Any]] = []
        if per_source_hits:
            max_len = max(len(h) for h in per_source_hits)
            for idx in range(max_len):
                for bucket in per_source_hits:
                    if idx < len(bucket):
                        raw_hits.append(bucket[idx])

        # Deduplicate by SMILES and strictly filter out any Enamine catalog
        seen_smi: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for h in raw_hits:
            if _is_excluded_vendor(h.get("catalog")) or _is_excluded_vendor(h.get("id")):
                continue
            smi = (h.get("smiles") or "").strip()
            if not smi or smi in seen_smi:
                continue
            seen_smi.add(smi)
            deduped.append(h)
            if len(deduped) >= max_hits:
                break

        csv_ref: Optional[str] = None
        if self._storage is not None and deduped:
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=["id", "smiles", "source", "catalog", "mw", "logp", "tpsa"])
            writer.writeheader()
            for h in deduped:
                writer.writerow({k: h.get(k, "") for k in writer.fieldnames})
            csv_ref = await _store_artifact(
                self._storage,
                "csv",
                buf.getvalue(),
                {"filename": f"open_chemspace_{mode}.csv", "description": f"Open chemical space hits ({len(deduped)})"},
            )

        status_str = ", ".join(f"{k}: {v}" for k, v in source_status.items())
        top_lines = [
            f"  - {h['id']} [{h['source']}/{h['catalog']}]: {h['smiles']}"
            for h in deduped[:15]
        ]
        summary = (
            f"Federated open chemical space search ({mode}, Enamine excluded) returned {len(deduped)} unique hit(s) "
            f"[{status_str}]."
            + (f"\nArtifact: csv_ref={csv_ref}" if csv_ref else "")
            + ("\nTop hits:\n" + "\n".join(top_lines) if top_lines else "\nNo hits returned.")
        )
        return ToolResult.text(
            summary,
            metadata={"hits": deduped, "csv_ref": csv_ref, "source_status": source_status},
        )


class SearchLocalChemspaceTool(ContainerTool):
    """Query Aevom's self-hosted permissive local chemical space index (FPSim2 + RDKit SubstructLibrary + USRCAT/USearch)."""

    name = "search_local_chemspace"
    description = (
        "Search the mounted self-hosted open chemical space index (FPSim2 2D Morgan Tanimoto, "
        "RDKit SubstructLibrary SMARTS matching, or 3D USRCAT/USearch shape+pharmacophore HNSW) "
        "over non-Enamine open catalogs (ZINC20/22 open subset, MolPort, ChEMBL, PubChem, or "
        "user libraries built via scripts/build_chemspace_index.py)."
    )
    data_io_category = DataIOCategory.OUTPUT_STORES
    default_timeout = 60.0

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
                        "query": {"type": "string", "description": "Query SMILES, SMARTS (for substructure), or 3D SDF."},
                        "mode": {
                            "type": "string",
                            "enum": ["similarity_2d", "substructure", "shape_3d"],
                            "default": "similarity_2d",
                        },
                        "threshold": {"type": "number", "default": 0.50},
                        "top_k": {"type": "integer", "default": 50, "minimum": 1, "maximum": 500},
                        "mw_max": {"type": "number"},
                        "logp_max": {"type": "number"},
                    },
                    "required": ["query"],
                },
            },
        }

    async def _post_search(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/chemspace/search", payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        raw_mode = str(arguments.get("mode", "similarity_2d")).strip().lower()
        mode_aliases = {
            "2d_similarity": "similarity_2d",
            "3d_shape": "shape_3d",
            "similarity": "similarity_2d",
        }
        mode = mode_aliases.get(raw_mode, raw_mode)
        resp = await self._post_search(
            {
                "query": arguments["query"],
                "mode": mode,
                "threshold": float(arguments.get("threshold", 0.50)),
                "top_k": int(arguments.get("top_k", 50)),
                "mw_max": arguments.get("mw_max"),
                "logp_max": arguments.get("logp_max"),
            }
        )
        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "Local chemical space search failed.")

        hits = resp.get("hits") or []
        csv_ref: Optional[str] = None
        if self._storage is not None and hits:
            buf = io.StringIO()
            cols = ["id", "smiles", "catalog", "license", "mw", "logp", "tpsa", "similarity_2d", "usrcat_sim"]
            writer = csv.DictWriter(buf, fieldnames=cols)
            writer.writeheader()
            for h in hits:
                writer.writerow({k: h.get(k, "") for k in cols})
            csv_ref = await _store_artifact(
                self._storage,
                "csv",
                buf.getvalue(),
                {"filename": f"local_chemspace_{resp['mode']}.csv", "description": f"Local chemspace hits ({len(hits)})"},
            )

        lines = [
            f"  - {h['id']} [{h['catalog']}]: "
            + (f"Tanimoto={h['similarity_2d']:.3f} " if "similarity_2d" in h else "")
            + (f"USRCAT={h['usrcat_sim']:.3f} " if "usrcat_sim" in h else "")
            + f"MW={h.get('mw')} | {h['smiles']}"
            for h in hits[:15]
        ]
        summary = (
            f"Local open chemical space ({resp['mode']}) returned {len(hits)} hit(s)."
            + (f" Artifact: csv_ref={csv_ref}" if csv_ref else "")
            + ("\nTop hits:\n" + "\n".join(lines) if lines else "\nNo hits matched criteria.")
        )
        return ToolResult.text(summary, metadata={"hits": hits, "csv_ref": csv_ref, "mode": resp["mode"]})
