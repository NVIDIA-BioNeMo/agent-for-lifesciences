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

"""DEL (DNA-Encoded Library) curation and informatics tools.

Two tools over the RDKit service's DEL endpoints:

- ``del_curate``: cleaves DNA-attachment linker stubs (PEG-amide, propargyl-
  amide, click triazole, azido/alkynyl handles, dummy attachment atoms, or
  custom SMARTS), methyl-caps attachment points to produce realistic off-DNA
  structures, canonicalizes and deduplicates SMILES, and aggregates read counts
  into a clean stored CSV ready for ``del_analyze``, ``molecule_gates``, or
  ``dock_library``.

- ``del_analyze``: decomposes a DEL table into BRICS monosynthons and disynthon
  pairs with Fisher exact enrichment + Benjamini-Hochberg FDR q-values, and
  trains a PU-bagged ensemble (RandomForest / HistGradientBoosting) with
  Murcko scaffold-split cross-validation, epistemic uncertainty, and optional
  counter-target selectivity scoring.
"""

from __future__ import annotations

import csv
import io
import logging
import os
from typing import Any, Optional

from api.storage import ArtifactNotFoundError, InvalidReferenceError

from .base import ContainerTool, DataIOCategory, ToolResult

logger = logging.getLogger(__name__)

DEL_TIMEOUT_S = 300.0


def _sniff_csv_rows(text: str) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV or TSV artifact into (fieldnames, rows)."""
    sample = "\n".join(text.splitlines()[:5])
    delimiter = "\t" if ("\t" in sample and "," not in sample) else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    fieldnames = [f.strip() for f in (reader.fieldnames or []) if f]
    rows: list[dict[str, str]] = []
    for raw in reader:
        cleaned = {
            (k.strip() if isinstance(k, str) else k): (v.strip() if isinstance(v, str) else v)
            for k, v in raw.items()
            if k is not None
        }
        rows.append(cleaned)
    return fieldnames, rows


def _pick_column(
    fieldnames: list[str],
    explicit: Optional[str],
    candidates: tuple[str, ...],
) -> Optional[str]:
    if explicit:
        for col in fieldnames:
            if col == explicit or col.lower() == explicit.lower():
                return col
        return None
    lower_map = {c.lower(): c for c in fieldnames}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for cand in candidates:
        for col in fieldnames:
            if cand in col.lower():
                return col
    return None


def _parse_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class DelCurateTool(ContainerTool):
    """Cleave DNA-attachment linkers, cap off-DNA structures, and aggregate counts."""

    @property
    def name(self) -> str:
        return "del_curate"

    @property
    def summary_template(self) -> str:
        return "Curating DEL library (linker cleavage & count aggregation)..."

    @property
    def service_url(self) -> str:
        return os.environ.get("RDKIT_SERVICE_URL", "http://rdkit:8000")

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
                    "Cleave DNA-attachment linkers from a raw DEL table, methyl-cap "
                    "off-DNA structures, deduplicate canonical SMILES, and sum read "
                    "counts. Call before del_analyze, molecule_gates, or dock_library."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "library_ref": {
                            "type": "string",
                            "description": "Stored CSV/TSV DEL table.",
                            "x-aevom-reference": {"data_type": "csv"},
                        },
                        "records": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": "Inline records [{'id', 'smiles', 'count': ...}].",
                        },
                        "smiles_column": {"type": "string", "description": "SMILES column (auto-detected)."},
                        "id_column": {"type": "string", "description": "ID column (auto-detected)."},
                        "count_columns": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Count columns to sum (auto-detected if omitted).",
                        },
                        "linker_smarts": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Custom linker SMARTS tried before built-in patterns.",
                        },
                        "cap_with_methyl": {
                            "type": "boolean",
                            "default": True,
                            "description": "Cap cleaved bonds with -CH3 (True) or -H (False).",
                        },
                        "dedup": {
                            "type": "boolean",
                            "default": True,
                            "description": "Collapse duplicate off-DNA SMILES and sum their read counts.",
                        },
                        "description": {
                            "type": "string",
                            "description": "Optional label for the curated CSV artifact.",
                        },
                    },
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        library_ref = (arguments.get("library_ref") or "").strip()
        inline_records = arguments.get("records")
        if not library_ref and not inline_records:
            return ToolResult.invalid_arguments(
                "Provide either 'library_ref' (a stored CSV) or inline 'records'."
            )

        records: list[dict[str, Any]] = []
        if library_ref:
            if self._storage is None:
                return ToolResult.error("Storage service is not available.")
            try:
                raw_bytes = await self._storage.retrieve(library_ref)
            except (InvalidReferenceError, ArtifactNotFoundError) as exc:
                return ToolResult.invalid_arguments(str(exc))
            fieldnames, rows = _sniff_csv_rows(raw_bytes.decode("utf-8", errors="replace"))
            if not rows:
                return ToolResult.invalid_arguments(f"'{library_ref}' contains no rows.")

            smiles_col = _pick_column(
                fieldnames,
                arguments.get("smiles_column"),
                ("smiles", "canonical_smiles", "smi", "structure"),
            )
            if not smiles_col:
                return ToolResult.invalid_arguments(
                    f"Could not find a SMILES column in '{library_ref}'. "
                    f"Available columns: {', '.join(fieldnames)}."
                )
            id_col = _pick_column(
                fieldnames,
                arguments.get("id_column"),
                ("id", "compound_id", "compound", "name", "molecule_id", "catalog_id"),
            )
            explicit_counts = arguments.get("count_columns")
            if explicit_counts:
                count_cols = [c for c in explicit_counts if c in fieldnames]
            else:
                count_cols = [
                    c
                    for c in fieldnames
                    if c not in (smiles_col, id_col)
                    and (
                        c.lower() == "count"
                        or "count" in c.lower()
                        or c.lower().startswith("enrichment")
                    )
                ]
            for idx, row in enumerate(rows):
                entry: dict[str, Any] = {
                    "id": (row.get(id_col) if id_col else None) or f"del_{idx + 1}",
                    "smiles": row.get(smiles_col) or "",
                }
                for col in count_cols:
                    val = _parse_float(row.get(col))
                    if val is not None:
                        entry[col] = val
                records.append(entry)
        else:
            if not isinstance(inline_records, list):
                return ToolResult.invalid_arguments("'records' must be an array of objects.")
            records = list(inline_records)

        payload: dict[str, Any] = {
            "records": records,
            "cap_with_methyl": bool(arguments.get("cap_with_methyl", True)),
            "dedup": bool(arguments.get("dedup", True)),
        }
        if arguments.get("linker_smarts"):
            payload["linker_smarts"] = list(arguments["linker_smarts"])

        try:
            response = await self._call_service(
                endpoint="/del-curate",
                method="POST",
                json_data=payload,
                timeout=DEL_TIMEOUT_S,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("DEL curation call failed")
            return ToolResult.error(f"Failed to call RDKit /del-curate: {exc}")

        if not response.get("success"):
            err = response.get("error") or "DEL curation failed"
            if "Invalid linker SMARTS" in err:
                return ToolResult.invalid_arguments(err)
            return ToolResult.error(err)

        curated = response.get("curated") or []
        count_columns = response.get("count_columns") or []

        curated_ref = None
        if self._storage is not None and curated:
            buf = io.StringIO()
            fieldnames_out = [
                "id",
                "smiles",
                *count_columns,
                "linker_cleaved",
                "matched_linker",
                "merged_count",
            ]
            writer = csv.DictWriter(buf, fieldnames=fieldnames_out, extrasaction="ignore")
            writer.writeheader()
            for row in curated:
                writer.writerow(row)
            curated_ref = await self._storage.store(
                data_type="csv",
                content=buf.getvalue().encode("utf-8"),
                metadata={
                    "source": self.name,
                    "input_ref": library_ref or None,
                    "input_count": response.get("input_count", len(records)),
                    "unique_count": response.get("unique_count", len(curated)),
                    "linkers_cleaved": response.get("linkers_cleaved", 0),
                    "duplicates_merged": response.get("duplicates_merged", 0),
                    "count_columns": count_columns,
                },
                description=arguments.get("description")
                or f"Curated off-DNA DEL library ({len(curated)} unique compounds)",
            )

        lines = [
            f"Curated DEL library: {response.get('input_count', 0)} input row(s) -> "
            f"{response.get('unique_count', 0)} unique off-DNA compound(s) "
            f"({response.get('linkers_cleaved', 0)} linker(s) cleaved, "
            f"{response.get('duplicates_merged', 0)} duplicate(s) merged, "
            f"{len(response.get('invalid') or [])} invalid).",
        ]
        if curated_ref:
            lines.append(
                f"Curated CSV stored as '{curated_ref}' "
                f"(columns: id, smiles{', ' + ', '.join(count_columns) if count_columns else ''}, "
                "linker_cleaved, matched_linker, merged_count)."
            )
            lines.append(
                f"Next: run del_analyze(library_ref='{curated_ref}', target_count_column=...) "
                "for BRICS synthon enrichment and PU-bagged ML hit scoring."
            )

        metadata = {
            "curated_ref": curated_ref,
            "input_count": response.get("input_count", 0),
            "unique_count": response.get("unique_count", 0),
            "linkers_cleaved": response.get("linkers_cleaved", 0),
            "duplicates_merged": response.get("duplicates_merged", 0),
            "count_columns": count_columns,
            "invalid": response.get("invalid", [])[:20],
        }
        return ToolResult.text("\n".join(lines), metadata=metadata)


class DelAnalyzeTool(ContainerTool):
    """BRICS synthon enrichment and PU-bagged ML ensemble for DEL hit triage."""

    @property
    def name(self) -> str:
        return "del_analyze"

    @property
    def summary_template(self) -> str:
        return "Analyzing DEL synthon enrichment and training PU-bagged ML ensemble..."

    @property
    def service_url(self) -> str:
        return os.environ.get("RDKIT_SERVICE_URL", "http://rdkit:8000")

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
                    "DEL hit triage: BRICS monosynthon/disynthon Fisher+FDR enrichment, "
                    "scaffold-CV PU-bagged ML ensemble with uncertainty, optional "
                    "counter-target selectivity model, and external candidate scoring."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "library_ref": {
                            "type": "string",
                            "description": "Stored CSV/TSV DEL table.",
                            "x-aevom-reference": {"data_type": "csv"},
                        },
                        "records": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": "Inline DEL records [{'id', 'smiles', 'target_count', ...}].",
                        },
                        "smiles_column": {"type": "string"},
                        "id_column": {"type": "string"},
                        "target_count_column": {"type": "string", "description": "On-target count column."},
                        "counter_count_column": {"type": "string", "description": "Counter-target count column for selectivity."},
                        "matrix_count_column": {"type": "string", "description": "Matrix/bead control count column."},
                        "candidates_ref": {"type": "string", "description": "Stored CSV/SMILES of external candidates to score."},
                        "candidate_smiles": {"type": "array", "items": {"type": "string"}, "description": "Inline candidate SMILES to score."},
                        "enrichment_threshold": {"type": "number", "description": "Positive-label enrichment cutoff (default max(2.0, Q75))."},
                        "min_target_count": {"type": "number", "default": 1.0, "description": "Min on-target count for positive label."},
                        "selectivity_threshold": {"type": "number", "default": 2.0, "description": "Min (target+1)/(counter+1) ratio for selective positives."},
                        "model_type": {
                            "type": "string",
                            "enum": ["random_forest", "hist_gb"],
                            "default": "random_forest",
                        },
                        "n_bags": {
                            "type": "integer",
                            "minimum": 3,
                            "maximum": 50,
                            "default": 15,
                        },
                        "cv_folds": {
                            "type": "integer",
                            "minimum": 2,
                            "maximum": 10,
                            "default": 5,
                        },
                        "top": {
                            "type": "integer",
                            "minimum": 5,
                            "maximum": 100,
                            "default": 20,
                        },
                    },
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        library_ref = (arguments.get("library_ref") or "").strip()
        inline_records = arguments.get("records")
        if not library_ref and not inline_records:
            return ToolResult.invalid_arguments(
                "Provide either 'library_ref' (stored DEL CSV) or inline 'records'."
            )

        records: list[dict[str, Any]] = []
        if library_ref:
            if self._storage is None:
                return ToolResult.error("Storage service is not available.")
            try:
                raw_bytes = await self._storage.retrieve(library_ref)
            except (InvalidReferenceError, ArtifactNotFoundError) as exc:
                return ToolResult.invalid_arguments(str(exc))
            fieldnames, rows = _sniff_csv_rows(raw_bytes.decode("utf-8", errors="replace"))
            if not rows:
                return ToolResult.invalid_arguments(f"'{library_ref}' contains no rows.")

            smiles_col = _pick_column(
                fieldnames,
                arguments.get("smiles_column"),
                ("smiles", "canonical_smiles", "smi", "structure"),
            )
            if not smiles_col:
                return ToolResult.invalid_arguments(
                    f"Could not find a SMILES column in '{library_ref}'. "
                    f"Available columns: {', '.join(fieldnames)}."
                )
            id_col = _pick_column(
                fieldnames,
                arguments.get("id_column"),
                ("id", "compound_id", "compound", "name", "molecule_id"),
            )
            target_col = _pick_column(
                fieldnames,
                arguments.get("target_count_column"),
                ("target_count", "count", "reads", "on_target_count"),
            )
            if not target_col:
                # Fallback: pick first column containing 'count'
                target_col = next(
                    (c for c in fieldnames if "count" in c.lower()), None
                )
            if not target_col:
                return ToolResult.invalid_arguments(
                    f"Specify 'target_count_column' for '{library_ref}'. "
                    f"Available columns: {', '.join(fieldnames)}."
                )
            counter_col = (
                _pick_column(fieldnames, arguments.get("counter_count_column"), ())
                if arguments.get("counter_count_column")
                else _pick_column(
                    fieldnames, None, ("counter_count", "off_target_count", "paralog_count")
                )
            )
            matrix_col = (
                _pick_column(fieldnames, arguments.get("matrix_count_column"), ())
                if arguments.get("matrix_count_column")
                else _pick_column(
                    fieldnames, None, ("matrix_count", "beads_count", "control_count", "blank_count")
                )
            )
            if arguments.get("counter_count_column") and not counter_col:
                return ToolResult.invalid_arguments(
                    f"counter_count_column '{arguments['counter_count_column']}' not found in '{library_ref}'. "
                    f"Available: {', '.join(fieldnames)}."
                )
            if arguments.get("matrix_count_column") and not matrix_col:
                return ToolResult.invalid_arguments(
                    f"matrix_count_column '{arguments['matrix_count_column']}' not found in '{library_ref}'. "
                    f"Available: {', '.join(fieldnames)}."
                )

            for idx, row in enumerate(rows):
                entry: dict[str, Any] = {
                    "id": (row.get(id_col) if id_col else None) or f"del_{idx + 1}",
                    "smiles": row.get(smiles_col) or "",
                    "target_count": _parse_float(row.get(target_col)) or 0.0,
                }
                if counter_col:
                    c_val = _parse_float(row.get(counter_col))
                    if c_val is not None:
                        entry["counter_count"] = c_val
                if matrix_col:
                    m_val = _parse_float(row.get(matrix_col))
                    if m_val is not None:
                        entry["matrix_count"] = m_val
                records.append(entry)
        else:
            if not isinstance(inline_records, list):
                return ToolResult.invalid_arguments("'records' must be an array of objects.")
            records = list(inline_records)

        # Optional external candidates
        candidates: list[dict[str, Any]] = []
        for idx, smi in enumerate(arguments.get("candidate_smiles") or []):
            if isinstance(smi, str) and smi.strip():
                candidates.append({"id": f"cand_{idx + 1}", "smiles": smi.strip()})
        cand_ref = (arguments.get("candidates_ref") or "").strip()
        if cand_ref:
            if self._storage is None:
                return ToolResult.error("Storage service is not available.")
            try:
                cand_bytes = await self._storage.retrieve(cand_ref)
            except (InvalidReferenceError, ArtifactNotFoundError) as exc:
                return ToolResult.invalid_arguments(str(exc))
            cand_text = cand_bytes.decode("utf-8", errors="replace")
            if "," in cand_text.splitlines()[0] or "\t" in cand_text.splitlines()[0]:
                cfields, crows = _sniff_csv_rows(cand_text)
                csmi_col = _pick_column(
                    cfields, None, ("smiles", "canonical_smiles", "smi", "structure")
                )
                cid_col = _pick_column(cfields, None, ("id", "compound", "name"))
                if csmi_col:
                    for idx, crow in enumerate(crows):
                        smi = (crow.get(csmi_col) or "").strip()
                        if smi:
                            candidates.append({
                                "id": (crow.get(cid_col) if cid_col else None) or f"cand_{idx + 1}",
                                "smiles": smi,
                            })
            else:
                for idx, line in enumerate(cand_text.splitlines()):
                    parts = line.split()
                    if parts:
                        candidates.append({
                            "id": parts[1] if len(parts) > 1 else f"cand_{idx + 1}",
                            "smiles": parts[0],
                        })

        payload: dict[str, Any] = {
            "records": records,
            "min_target_count": float(arguments.get("min_target_count", 1.0)),
            "selectivity_threshold": float(arguments.get("selectivity_threshold", 2.0)),
            "model_type": str(arguments.get("model_type") or "random_forest"),
            "n_bags": int(arguments.get("n_bags", 15)),
            "cv_folds": int(arguments.get("cv_folds", 5)),
        }
        if arguments.get("enrichment_threshold") is not None:
            payload["enrichment_threshold"] = float(arguments["enrichment_threshold"])
        if candidates:
            payload["candidates"] = candidates

        try:
            response = await self._call_service(
                endpoint="/del-analyze",
                method="POST",
                json_data=payload,
                timeout=DEL_TIMEOUT_S,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("DEL analysis call failed")
            return ToolResult.error(f"Failed to call RDKit /del-analyze: {exc}")

        if not response.get("success"):
            return ToolResult.error(response.get("error") or "DEL analysis failed")

        summary = response.get("summary") or {}
        cv = response.get("cv_metrics") or {}
        sel_cv = response.get("selectivity_cv_metrics")
        monos = response.get("monosynthons") or []
        dis = response.get("disynthons") or []
        scored_records = response.get("scored_records") or []
        scored_candidates = response.get("scored_candidates") or []
        top = int(arguments.get("top", 20))

        # Store full ranked tables in session storage for python_execute / downstream tools.
        ranked_ref = None
        synthons_ref = None
        if self._storage is not None and scored_records:
            buf = io.StringIO()
            cols = list(scored_records[0].keys())
            writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(scored_records)
            ranked_ref = await self._storage.store(
                data_type="csv",
                content=buf.getvalue().encode("utf-8"),
                metadata={
                    "source": self.name,
                    "library_ref": library_ref or None,
                    "cv_metrics": cv,
                    "selectivity_cv_metrics": sel_cv,
                },
                description=f"DEL PU-bagged rankings ({len(scored_records)} compounds)",
            )
        if self._storage is not None and (monos or dis):
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow([
                "level",
                "synthon",
                "n_total",
                "n_enriched",
                "hit_rate",
                "enrichment_ratio",
                "p_value",
                "q_value",
                "mean_target_count",
                "mean_selectivity_ratio",
            ])
            for level, rows_syn in (("monosynthon", monos), ("disynthon", dis)):
                for s in rows_syn:
                    writer.writerow([
                        level,
                        s["synthon"],
                        s["n_total"],
                        s["n_enriched"],
                        s["hit_rate"],
                        s["enrichment_ratio"],
                        s["p_value"],
                        s["q_value"],
                        s["mean_target_count"],
                        s.get("mean_selectivity_ratio", ""),
                    ])
            synthons_ref = await self._storage.store(
                data_type="csv",
                content=buf.getvalue().encode("utf-8"),
                metadata={"source": self.name, "library_ref": library_ref or None},
                description=f"DEL BRICS synthon enrichment ({len(monos)} mono, {len(dis)} di)",
            )

        # Build compact candidate-ledger score map (top scored candidates or top 50 library hits).
        del_scores: dict[str, dict[str, float]] = {}
        for row in (scored_candidates or scored_records[:50]):
            smi = row.get("smiles")
            if not smi:
                continue
            entry_scores: dict[str, float] = {
                "del_pu_score": float(row["pu_score"]),
                "del_pu_uncertainty": float(row["pu_uncertainty"]),
            }
            if row.get("enrichment") is not None:
                entry_scores["del_enrichment"] = float(row["enrichment"])
            if row.get("selectivity_score") is not None:
                entry_scores["del_selectivity_score"] = float(row["selectivity_score"])
            if row.get("selectivity_uncertainty") is not None:
                entry_scores["del_selectivity_uncertainty"] = float(row["selectivity_uncertainty"])
            del_scores[smi] = entry_scores

        # Format human-readable summary.
        lines = [
            f"DEL Analysis Summary: {summary.get('total_records', 0)} compound(s) "
            f"({summary.get('n_enriched', 0)} enriched / {summary.get('n_unlabeled', 0)} unlabeled, "
            f"{summary.get('unique_scaffolds', 0)} Murcko scaffolds, "
            f"{summary.get('unique_monosynthons', 0)} BRICS monosynthons).",
        ]
        if cv.get("evaluated"):
            lines.append(
                f"Scaffold-split {cv.get('folds', 5)}-fold CV ({cv.get('model_type')}, "
                f"{cv.get('n_bags')} PU bags): ROC-AUC={cv.get('roc_auc', 'n/a')}, "
                f"PR-AUC={cv.get('pr_auc', 'n/a')}, EF@5%={cv.get('ef_5pct', 'n/a')}, "
                f"EF@10%={cv.get('ef_10pct', 'n/a')}."
            )
        elif cv.get("reason"):
            lines.append(f"Scaffold-split CV note: {cv['reason']}")

        if sel_cv and sel_cv.get("evaluated"):
            lines.append(
                f"Counter-target selectivity PU CV: ROC-AUC={sel_cv.get('roc_auc', 'n/a')}, "
                f"PR-AUC={sel_cv.get('pr_auc', 'n/a')}, EF@5%={sel_cv.get('ef_5pct', 'n/a')}."
            )

        if monos:
            lines.append("\nTop enriched BRICS monosynthons (Fisher exact + BH-FDR):")
            for s in monos[:8]:
                sel_part = (
                    f", sel={s['mean_selectivity_ratio']:.2f}x"
                    if s.get("mean_selectivity_ratio") is not None
                    else ""
                )
                lines.append(
                    f"  - {s['synthon']}  (n={s['n_enriched']}/{s['n_total']}, "
                    f"EF={s['enrichment_ratio']:.2f}x, q={s['q_value']:.4g}{sel_part})"
                )
        if dis:
            lines.append("\nTop enriched BRICS disynthon pairs:")
            for s in dis[:6]:
                lines.append(
                    f"  - {s['synthon']}  (n={s['n_enriched']}/{s['n_total']}, "
                    f"EF={s['enrichment_ratio']:.2f}x, q={s['q_value']:.4g})"
                )

        if scored_candidates:
            lines.append(f"\nTop scored external candidates ({len(scored_candidates)} total):")
            for row in scored_candidates[:top]:
                sel_part = (
                    f", sel_score={row['selectivity_score']:.3f}±{row['selectivity_uncertainty']:.3f}"
                    if row.get("selectivity_score") is not None
                    else ""
                )
                lines.append(
                    f"  - {row['id']}: PU={row['pu_score']:.3f}±{row['pu_uncertainty']:.3f}"
                    f"{sel_part}  {row['smiles']}"
                )
        elif scored_records:
            lines.append(f"\nTop ranked DEL compounds (showing {min(top, len(scored_records))} of {len(scored_records)}):")
            for row in scored_records[:top]:
                sel_part = (
                    f", sel={row['selectivity_score']:.3f}"
                    if row.get("selectivity_score") is not None
                    else ""
                )
                lines.append(
                    f"  - {row['id']}: PU={row['pu_score']:.3f}±{row['pu_uncertainty']:.3f}"
                    f"{sel_part}, count={row['target_count']:g}, EF={row['enrichment']:.2f}x"
                )

        if ranked_ref or synthons_ref:
            lines.append("")
            if ranked_ref:
                lines.append(f"Full ranked DEL table stored as '{ranked_ref}'.")
            if synthons_ref:
                lines.append(f"BRICS synthon enrichment table stored as '{synthons_ref}'.")

        metadata = {
            "summary": summary,
            "cv_metrics": cv,
            "selectivity_cv_metrics": sel_cv,
            "ranked_ref": ranked_ref,
            "synthons_ref": synthons_ref,
            "top_monosynthons": monos[:15],
            "top_disynthons": dis[:15],
            "del_scores": del_scores,
        }
        return ToolResult.text("\n".join(lines), metadata=metadata)
