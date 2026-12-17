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

"""Project SAR ML (XGBoost GPU/CPU + Chemprop v2 MPNN) and pure-CPU cheminformatics tools (MMP, R-group, Diversity, Aggregators)."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
from typing import Any, Optional

from api.storage.service import ArtifactNotFoundError, InvalidReferenceError

from .base import ContainerTool, DataIOCategory, ToolResult

logger = logging.getLogger(__name__)


def _admet_url() -> str:
    return os.environ.get("ADMET_SERVICE_URL", "http://admet:8000").rstrip("/")


def _rdkit_url() -> str:
    return os.environ.get("RDKIT_SERVICE_URL", "http://rdkit:8000").rstrip("/")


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


def _load_compound_table(text: str, activity_col: Optional[str] = None) -> list[dict[str, Any]]:
    """Parse compounds (id, smiles, optional activity/y) from JSON, CSV, or SMILES text."""
    stripped = text.lstrip()
    if stripped.startswith(("[", "{")):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, (list, dict)):
            rows = parsed if isinstance(parsed, list) else parsed.get("compounds") or parsed.get("hits") or parsed.get("dataset") or []
            out = []
            for i, r in enumerate(rows):
                if not isinstance(r, dict):
                    continue
                smi = r.get("smiles") or r.get("canonical_smiles")
                if not smi:
                    continue
                act = r.get(activity_col) if activity_col else (r.get("activity") if r.get("activity") is not None else r.get("y"))
                out.append({"id": str(r.get("id") or r.get("compound_id") or f"cmpd_{i+1}"), "smiles": smi, "activity": act, "y": act})
            return out

    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if lines and ("," in lines[0] or "\t" in lines[0]):
        delim = "\t" if "\t" in lines[0] and "," not in lines[0] else ","
        reader = csv.DictReader(io.StringIO(text), delimiter=delim)
        if reader.fieldnames:
            lower_map = {k.lower(): k for k in reader.fieldnames}
            smi_k = lower_map.get("smiles") or lower_map.get("canonical_smiles")
            id_k = lower_map.get("id") or lower_map.get("compound_id") or lower_map.get("name")
            act_k = (
                (activity_col if activity_col in reader.fieldnames else lower_map.get((activity_col or "").lower()))
                or lower_map.get("activity")
                or lower_map.get("y")
                or lower_map.get("pic50")
                or lower_map.get("pki")
                or lower_map.get("active")
            )
            if smi_k:
                out = []
                for i, row in enumerate(reader):
                    smi = (row.get(smi_k) or "").strip()
                    if not smi:
                        continue
                    act_val: Optional[float] = None
                    if act_k and row.get(act_k) not in (None, ""):
                        raw_v = str(row[act_k]).strip()
                        try:
                            act_val = float(raw_v)
                        except ValueError:
                            low_v = raw_v.lower()
                            if low_v in ("true", "yes", "active"):
                                act_val = 1.0
                            elif low_v in ("false", "no", "inactive"):
                                act_val = 0.0
                            else:
                                act_val = None
                    out.append({"id": (row.get(id_k) or f"cmpd_{i+1}") if id_k else f"cmpd_{i+1}", "smiles": smi, "activity": act_val, "y": act_val})
                return out

    out = []
    for i, ln in enumerate(lines):
        parts = ln.split()
        out.append({"id": parts[1] if len(parts) > 1 else f"cmpd_{i+1}", "smiles": parts[0]})
    return out


class TrainSarModelTool(ContainerTool):
    """Train a Murcko scaffold-CV SAR model (XGBoost GPU/CPU or Chemprop v2 MPNN) in services/admet."""

    name = "train_sar_model"
    description = (
        "Train a project-specific SAR model (XGBoost on Morgan+RDKit features with GPU/CPU "
        "fallback, or Chemprop v2 MPNN) with leakage-free Bemis-Murcko scaffold cross-validation. "
        "Stores the serialized ensemble bundle as a session artifact for predict_sar_model."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 300.0

    @property
    def service_url(self) -> str:
        return _admet_url()

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dataset_ref": {"type": "string", "description": "CSV or JSON artifact ref with smiles & activity/y column."},
                        "dataset": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"smiles": {"type": "string"}, "y": {"type": "number"}},
                                "required": ["smiles", "y"],
                            },
                            "description": "Alternative inline list of {'smiles', 'y'} training records.",
                        },
                        "activity_column": {"type": "string", "description": "Optional CSV column name for target activity."},
                        "task": {"type": "string", "enum": ["regression", "classification"], "default": "regression"},
                        "model_type": {"type": "string", "enum": ["xgboost", "chemprop"], "default": "xgboost"},
                        "n_folds": {"type": "integer", "default": 5, "minimum": 2, "maximum": 10},
                        "target_name": {"type": "string", "default": "pIC50"},
                    },
                },
            },
        }

    async def _post_train(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/sar/train", payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        storage = self._storage
        dataset = arguments.get("dataset")
        if arguments.get("dataset_ref"):
            if storage is None:
                return ToolResult.error("Storage is required to read dataset_ref.")
            try:
                text = await _read_text(storage, arguments["dataset_ref"])
                dataset = _load_compound_table(text, activity_col=arguments.get("activity_column"))
            except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                return ToolResult.error(f"Could not read dataset_ref: {exc}")
        if not dataset:
            return ToolResult.error("Provide dataset_ref or inline dataset records.")

        resp = await self._post_train(
            {
                "dataset": dataset,
                "task": arguments.get("task", "regression"),
                "model_type": arguments.get("model_type", "xgboost"),
                "n_folds": int(arguments.get("n_folds", 5)),
                "target_name": arguments.get("target_name", "pIC50"),
            }
        )
        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "SAR model training failed.")

        model_ref: Optional[str] = None
        if storage is not None:
            model_ref = await _store_artifact(
                storage,
                "json",
                json.dumps(
                    {
                        "model_type": resp["model_type"],
                        "task": resp["task"],
                        "target_name": resp["target_name"],
                        "device_used": resp["device_used"],
                        "cv_metrics": resp["cv_metrics"],
                        "model_bundle_base64": resp["model_bundle_base64"],
                    }
                ),
                {"filename": f"sar_{resp['model_type']}_{resp['target_name']}.json", "description": f"Trained {resp['model_type']} SAR model ({resp['target_name']})"},
            )

        metrics_str = ", ".join(f"{k}={v}" for k, v in (resp.get("cv_metrics") or {}).items() if v is not None)
        summary = (
            f"Trained {resp['model_type']} ({resp['task']}, target={resp['target_name']}) on "
            f"{resp['num_samples']} compounds across {resp['num_scaffolds']} Murcko scaffolds "
            f"({resp['n_folds']}-fold scaffold CV, device={resp['device_used']}).\n"
            f"CV Metrics: {metrics_str}\n"
            + (f"Model artifact: model_ref={model_ref}" if model_ref else "")
        )
        clean_meta = {k: v for k, v in resp.items() if k != "model_bundle_base64"}
        clean_meta["model_ref"] = model_ref
        return ToolResult.text(summary, metadata=clean_meta)


class PredictSarModelTool(ContainerTool):
    """Score candidate molecules with a trained SAR model, returning predictions, epistemic uncertainty, and OOD flags."""

    name = "predict_sar_model"
    description = (
        "Predict activity for candidate molecules using a trained SAR model artifact from "
        "train_sar_model, reporting ensemble mean prediction, epistemic uncertainty (std across "
        "scaffold folds), and applicability domain (max training Tanimoto & out_of_domain flag)."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 180.0

    @property
    def service_url(self) -> str:
        return _admet_url()

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "model_ref": {"type": "string", "description": "Trained SAR model artifact ref from train_sar_model."},
                        "candidates_ref": {"type": "string", "description": "Candidate CSV/JSON/SMILES artifact ref."},
                        "candidates": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"id": {"type": "string"}, "smiles": {"type": "string"}},
                                "required": ["smiles"],
                            },
                            "description": "Alternative inline list of {'id', 'smiles'} candidate records.",
                        },
                        "candidate_smiles": {"type": "array", "items": {"type": "string"}},
                        "ood_threshold": {"type": "number", "default": 0.35},
                    },
                    "required": ["model_ref"],
                },
            },
        }

    async def _post_predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/sar/predict", payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        storage = self._storage
        if storage is None:
            return ToolResult.error("Storage is required for predict_sar_model.")
        try:
            model_doc = json.loads(await _read_text(storage, arguments["model_ref"]))
            bundle_b64 = model_doc["model_bundle_base64"]
        except Exception as exc:
            return ToolResult.error(f"Could not read model_ref: {exc}")

        candidates: list[dict[str, Any]] = []
        if arguments.get("candidates_ref"):
            try:
                candidates = _load_compound_table(await _read_text(storage, arguments["candidates_ref"]))
            except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                return ToolResult.error(f"Could not read candidates_ref: {exc}")
        elif arguments.get("candidates"):
            for i, c in enumerate(arguments["candidates"]):
                if isinstance(c, dict):
                    smi = str(c.get("smiles") or "").strip()
                    if smi:
                        candidates.append({"id": str(c.get("id") or c.get("compound_id") or f"cand_{i+1}"), "smiles": smi})
                elif isinstance(c, str) and c.strip():
                    candidates.append({"id": f"cand_{i+1}", "smiles": c.strip()})
        elif arguments.get("candidate_smiles"):
            candidates = [{"id": f"cand_{i+1}", "smiles": s} for i, s in enumerate(arguments["candidate_smiles"])]
        if not candidates:
            return ToolResult.error("Provide candidates_ref, candidates, or candidate_smiles.")

        resp = await self._post_predict(
            {
                "model_bundle_base64": bundle_b64,
                "candidates": candidates,
                "ood_threshold": float(arguments.get("ood_threshold", 0.35)),
            }
        )
        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "SAR prediction failed.")

        preds = resp.get("predictions") or []
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["id", "smiles", "prediction", "epistemic_std", "max_train_tanimoto", "out_of_domain"])
        writer.writeheader()
        for p in preds:
            writer.writerow({k: p.get(k, "") for k in writer.fieldnames})
        csv_ref = await _store_artifact(
            storage,
            "csv",
            buf.getvalue(),
            {"filename": "sar_predictions.csv", "description": f"SAR predictions ({len(preds)} compounds)"},
        )

        ood_n = sum(1 for p in preds if p.get("out_of_domain"))
        lines = [
            f"  {i + 1}. {p['id']}: {resp['target_name']}={p['prediction']:.3f} +/- {p['epistemic_std']:.3f} "
            f"(max_sim={p['max_train_tanimoto']:.2f}{', OOD!' if p['out_of_domain'] else ''}) | {p['smiles']}"
            for i, p in enumerate(preds[:15])
        ]
        summary = (
            f"Predicted {len(preds)} compound(s) with {resp['model_type']} ({ood_n} out-of-domain). "
            f"Artifact: csv_ref={csv_ref}\n" + "\n".join(lines)
        )
        sar_predictions = {
            p["smiles"]: {
                "sar_prediction": float(p["prediction"]),
                "sar_uncertainty": float(p["epistemic_std"]),
                "max_train_tanimoto": float(p["max_train_tanimoto"]),
            }
            for p in preds
            if p.get("smiles") and p.get("prediction") is not None
        }
        return ToolResult.text(summary, metadata={**resp, "csv_ref": csv_ref, "sar_predictions": sar_predictions})


class MmpAnalyzeTool(ContainerTool):
    """Matched Molecular Pair Analysis (rdMMPA) to extract SAR transforms and activity cliffs."""

    name = "mmp_analyze"
    description = (
        "Run Matched Molecular Pair Analysis (RDKit rdMMPA) over a labeled compound series "
        "to extract statistically recurring structural transforms (LHS >> RHS), mean/median "
        "delta activity, and single-point activity cliffs."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 120.0

    @property
    def service_url(self) -> str:
        return _rdkit_url()

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "compounds_ref": {"type": "string", "description": "CSV or JSON artifact ref with smiles & activity."},
                        "compounds": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"id": {"type": "string"}, "smiles": {"type": "string"}, "activity": {"type": "number"}},
                                "required": ["smiles", "activity"],
                            },
                        },
                        "activity_column": {"type": "string"},
                        "max_cuts": {"type": "integer", "default": 1, "minimum": 1, "maximum": 2},
                        "min_pairs": {"type": "integer", "default": 1},
                        "activity_cliff_delta": {"type": "number", "default": 1.5},
                    },
                },
            },
        }

    async def _post_mmp(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/mmp/analyze", payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        compounds = arguments.get("compounds")
        if arguments.get("compounds_ref"):
            if self._storage is None:
                return ToolResult.error("Storage is required to read compounds_ref.")
            try:
                compounds = _load_compound_table(await _read_text(self._storage, arguments["compounds_ref"]), activity_col=arguments.get("activity_column"))
            except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                return ToolResult.error(f"Could not read compounds_ref: {exc}")
        if not compounds:
            return ToolResult.error("Provide compounds_ref or compounds.")

        resp = await self._post_mmp(
            {
                "compounds": compounds,
                "max_cuts": int(arguments.get("max_cuts", 1)),
                "min_pairs": int(arguments.get("min_pairs", 1)),
                "activity_cliff_delta": float(arguments.get("activity_cliff_delta", 1.5)),
            }
        )
        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "MMP analysis failed.")

        report_ref = None
        if self._storage is not None:
            report_ref = await _store_artifact(
                self._storage,
                "json",
                json.dumps(resp, indent=2),
                {"filename": "mmp_transforms.json", "description": f"MMP analysis ({resp['num_transforms']} transforms)"},
            )
        t_lines = [
            f"  - {t['transform']} (n={t['count']}): mean delta={t['mean_delta']:+.2f} (std={t['std_delta']:.2f})"
            for t in (resp.get("transforms") or [])[:12]
        ]
        cliff_lines = [
            f"  - {c['from_id']} -> {c['to_id']}: delta={c['delta']:+.2f} "
            f"({c['from_activity']} -> {c['to_activity']}) via {c['transform']}"
            for c in (resp.get("activity_cliffs") or [])[:10]
        ]
        summary = (
            f"MMP analysis found {resp['num_transforms']} structural transform(s) and "
            f"{resp['num_activity_cliffs']} activity cliff(s)."
            + (f" Artifact: {report_ref}" if report_ref else "")
            + ("\nTop transforms:\n" + "\n".join(t_lines) if t_lines else "")
            + ("\nTop activity cliffs:\n" + "\n".join(cliff_lines) if cliff_lines else "")
        )
        return ToolResult.text(summary, metadata={**resp, "report_ref": report_ref})


class RgroupDecomposeTool(ContainerTool):
    """Decompose a congeneric series into Core + R1/R2/... SAR matrix using rdRGroupDecomposition."""

    name = "rgroup_decompose"
    description = (
        "Decompose a congeneric compound series around an explicit core SMARTS/SMILES "
        "(or auto-detected Maximum Common Substructure) into an R-group SAR table (Core, R1, R2, ...) "
        "with per-position substituent mean potency rankings."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 120.0

    @property
    def service_url(self) -> str:
        return _rdkit_url()

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "compounds_ref": {"type": "string"},
                        "compounds": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"id": {"type": "string"}, "smiles": {"type": "string"}, "activity": {"type": "number"}},
                                "required": ["smiles"],
                            },
                        },
                        "core_smarts": {"type": "string", "description": "Optional core SMARTS/SMILES (auto-MCS if omitted)."},
                        "activity_column": {"type": "string"},
                    },
                },
            },
        }

    async def _post_rgroup(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json("/rgroup/decompose", payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        compounds = arguments.get("compounds")
        if arguments.get("compounds_ref"):
            if self._storage is None:
                return ToolResult.error("Storage is required to read compounds_ref.")
            try:
                compounds = _load_compound_table(await _read_text(self._storage, arguments["compounds_ref"]), activity_col=arguments.get("activity_column"))
            except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                return ToolResult.error(f"Could not read compounds_ref: {exc}")
        if not compounds:
            return ToolResult.error("Provide compounds_ref or compounds.")

        resp = await self._post_rgroup({"compounds": compounds, "core_smarts": arguments.get("core_smarts")})
        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "R-group decomposition failed.")

        csv_ref = None
        if self._storage is not None and resp.get("table"):
            cols = ["id", "smiles", "activity", "Core", *resp.get("rgroup_columns", [])]
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=cols)
            writer.writeheader()
            for row in resp["table"]:
                writer.writerow({k: row.get(k, "") for k in cols})
            csv_ref = await _store_artifact(
                self._storage,
                "csv",
                buf.getvalue(),
                {"filename": "rgroup_table.csv", "description": f"R-group SAR matrix ({resp['num_matched']} matched)"},
            )

        rg_lines = []
        for col in resp.get("rgroup_columns") or []:
            top_subs = (resp.get("rgroup_summary") or {}).get(col) or []
            if top_subs:
                sub_str = ", ".join(
                    f"{s['substituent']} (mean={s['mean_activity']:.2f}, n={s['count']})"
                    for s in top_subs[:5]
                )
                rg_lines.append(f"  - {col}: {sub_str}")
        summary = (
            f"R-group decomposition matched {resp['num_matched']} compound(s) ({resp['num_unmatched']} unmatched) "
            f"across core `{resp['core_smarts']}` with positions {', '.join(resp['rgroup_columns']) or 'none'}."
            + (f" Artifact: csv_ref={csv_ref}" if csv_ref else "")
            + ("\nSubstituent SAR summary:\n" + "\n".join(rg_lines) if rg_lines else "")
        )
        return ToolResult.text(summary, metadata={**resp, "csv_ref": csv_ref})


class SelectDiverseCompoundsTool(ContainerTool):
    """Select chemically diverse subsets (MaxMinPicker or Butina clustering) & optionally flag colloidal aggregators."""

    name = "select_diverse_compounds"
    description = (
        "Select a chemically diverse subset of compounds using RDKit MaxMinPicker "
        "(optionally seeded with known actives to maximize novelty) or Butina sphere-exclusion "
        "clustering, with optional Shoichet colloidal aggregator risk screening."
    )
    data_io_category = DataIOCategory.BOTH
    default_timeout = 120.0

    @property
    def service_url(self) -> str:
        return _rdkit_url()

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "compounds_ref": {"type": "string"},
                        "compounds": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"id": {"type": "string"}, "smiles": {"type": "string"}},
                                "required": ["smiles"],
                            },
                        },
                        "n_pick": {"type": "integer", "default": 20},
                        "method": {"type": "string", "enum": ["maxmin", "butina"], "default": "maxmin"},
                        "butina_cutoff": {"type": "number", "default": 0.4},
                        "seed_smiles": {"type": "array", "items": {"type": "string"}},
                        "max_per_scaffold": {"type": "integer", "minimum": 1, "description": "Optional max compounds per Murcko scaffold."},
                        "exclude_high_risk_aggregators": {"type": "boolean", "default": True},
                    },
                },
            },
        }

    async def _post_rdkit(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.post_json(path, payload)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        compounds = arguments.get("compounds")
        if arguments.get("compounds_ref"):
            if self._storage is None:
                return ToolResult.error("Storage is required to read compounds_ref.")
            try:
                compounds = _load_compound_table(await _read_text(self._storage, arguments["compounds_ref"]))
            except (ArtifactNotFoundError, InvalidReferenceError) as exc:
                return ToolResult.error(f"Could not read compounds_ref: {exc}")
        if not compounds:
            return ToolResult.error("Provide compounds_ref or compounds.")

        excluded_aggregators: list[str] = []
        excluded_details: list[str] = []
        pool: list[dict[str, Any]] = []
        for idx, c in enumerate(compounds):
            if isinstance(c, dict):
                smi = str(c.get("smiles") or "").strip()
                if smi:
                    pool.append({**c, "id": str(c.get("id") or c.get("compound_id") or f"cmpd_{idx+1}"), "smiles": smi})
            elif isinstance(c, str) and c.strip():
                pool.append({"id": f"cmpd_{idx+1}", "smiles": c.strip()})
        if not pool:
            return ToolResult.error("No valid compounds with SMILES were provided.")
        if arguments.get("exclude_high_risk_aggregators", True):
            agg_resp = await self._post_rdkit("/alerts/aggregators", {"smiles": [c["smiles"] for c in pool]})
            if agg_resp.get("success"):
                agg_by_idx = {r["index"]: r for r in agg_resp.get("results") or []}
                filtered = []
                for idx, c in enumerate(pool):
                    rec = agg_by_idx.get(idx) or {}
                    if rec.get("risk") == "high":
                        label = str(c.get("id") or c["smiles"])
                        excluded_aggregators.append(label)
                        reasons = ", ".join(rec.get("reasons") or [])
                        excluded_details.append(f"{label} ({reasons})" if reasons else label)
                    else:
                        filtered.append(c)
                if not filtered:
                    return ToolResult.error(
                        f"All {len(pool)} candidate(s) were flagged as high-risk colloidal aggregators "
                        f"({', '.join(excluded_aggregators[:5])}). Pass exclude_high_risk_aggregators=false to override."
                    )
                pool = filtered

        resp = await self._post_rdkit(
            "/diversity/select",
            {
                "compounds": pool,
                "n_pick": int(arguments.get("n_pick", 20)),
                "method": arguments.get("method", "maxmin"),
                "butina_cutoff": float(arguments.get("butina_cutoff", 0.4)),
                "seed_smiles": arguments.get("seed_smiles"),
                "max_per_scaffold": arguments.get("max_per_scaffold"),
            },
        )
        if not resp.get("success"):
            return ToolResult.error(resp.get("error") or "Diversity selection failed.")

        selected = resp.get("selected") or []
        csv_ref = None
        if self._storage is not None and selected:
            buf = io.StringIO()
            cols = ["id", "smiles", "pick_rank", "nearest_picked_tanimoto", "cluster_id", "cluster_size"]
            writer = csv.DictWriter(buf, fieldnames=cols)
            writer.writeheader()
            for s in selected:
                writer.writerow({k: s.get(k, "") for k in cols})
            csv_ref = await _store_artifact(
                self._storage,
                "csv",
                buf.getvalue(),
                {"filename": f"diverse_{resp['method']}.csv", "description": f"Diverse selection ({len(selected)} compounds)"},
            )

        sel_lines = [
            f"  {s.get('pick_rank', i + 1)}. {s.get('id', f'cmpd_{i + 1}')} "
            f"(nearest_tanimoto={s.get('nearest_picked_tanimoto', 'N/A')}) | {s.get('smiles', '')}"
            for i, s in enumerate(selected[:15])
        ]
        summary = (
            f"Selected {len(selected)} diverse compound(s) via {resp['method']}"
            + (
                f" ({len(excluded_aggregators)} high-risk colloidal aggregator(s) excluded: "
                f"{', '.join(excluded_details[:10])})"
                if excluded_aggregators
                else ""
            )
            + (f". Artifact: csv_ref={csv_ref}" if csv_ref else ".")
            + ("\nSelected compounds:\n" + "\n".join(sel_lines) if sel_lines else "")
        )
        return ToolResult.text(
            summary,
            metadata={**resp, "excluded_aggregators": excluded_aggregators, "csv_ref": csv_ref},
        )
