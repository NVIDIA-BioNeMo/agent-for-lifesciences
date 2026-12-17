# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Labeled-set SAR ranking and score-enrichment validation tool.

Operationalizes ``benchmarks/FINDINGS.md`` ("ligand-nn is the only method that
worked, by a wide margin, on every pair -- and Aevom has no tool for it"):

1. **Rank candidate molecules against a labeled active/inactive set** using
   Morgan-fingerprint k-NN Tanimoto differential scoring (``sar_score`` in
   ``[-1, +1]``, higher = closer to known actives than to known inactives, or
   ``[0, 1]`` active similarity when only actives are provided), via the RDKit
   service's ``POST /sar-rank`` endpoint.
2. **Validate the labeled set's own SAR signal via Leave-One-Out (LOO)
   cross-validation**, reporting Mann-Whitney ROC-AUC with a 95% class-stratified
   bootstrap CI, ``beats_chance``, BEDROC (alpha=20), Enrichment Factor (EF@1%,
   EF@5%), Precision@k, and Spearman rho against continuous pActivity.
3. **Evaluate whether an existing candidate score enriches for actives**
   (``evaluate_score_column``, e.g. ``affinity_kcal_mol``, ``selectivity_delta``,
   ``pic50``), answering "does my docking or co-folding score actually separate
   known actives from inactives on this target?".
4. **Automatically file ``sar_score`` and ``active_tanimoto`` in the session's
   Candidate Ledger**, so ``query_candidates(rank_by="sar_score")`` and
   ``best_candidate(rank_by="sar_score")`` work immediately.
"""

from __future__ import annotations

import csv
import io
import logging
import os
from typing import Any, Optional

from api.conversations.candidates import is_lower_better
from api.storage import (
    ArtifactNotFoundError,
    InvalidReferenceError,
    format_storage_message,
    sdf_record_smiles,
)

from .base import ContainerTool, DataIOCategory, ToolResult
from .candidates import load_candidates, store_candidate
from .sar_metrics import evaluate_ranking

logger = logging.getLogger(__name__)

_SMILES_HEADERS = ("smiles", "canonical_smiles", "isomeric_smiles", "mol_smiles")
_ID_HEADERS = (
    "molecule_chembl_id",
    "id",
    "compound_id",
    "name",
    "mol_id",
    "chembl_id",
)
_LABEL_HEADERS = ("selective", "active", "is_active", "label", "hit")
_CONTINUOUS_HEADERS = ("delta_pactivity", "pactivity", "pic50", "pki", "pkd")

_TRUE_TOKENS = frozenset({"true", "1", "yes", "active", "selective", "hit", "pos", "positive"})
_FALSE_TOKENS = frozenset(
    {"false", "0", "no", "inactive", "non-selective", "nonselective", "decoy", "neg", "negative"}
)


def _find_column(fieldnames: list[str], candidates: tuple[str, ...]) -> Optional[str]:
    lower_map = {f.strip().lower(): f for f in fieldnames if f}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _parse_bool_label(raw: Any) -> Optional[bool]:
    if isinstance(raw, bool):
        return raw
    text = str(raw or "").strip().lower()
    if not text:
        return None
    if text in _TRUE_TOKENS:
        return True
    if text in _FALSE_TOKENS:
        return False
    return None


def _parse_float(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_labeled_csv(
    csv_text: str,
    *,
    label_column: Optional[str] = None,
    pactivity_threshold: float = 6.0,
    score_column: Optional[str] = None,
) -> tuple[list[dict[str, Any]], int, Optional[str]]:
    """Extract labeled compounds (plus optional continuous target and score column) from CSV."""
    reader = csv.DictReader(io.StringIO(csv_text))
    fieldnames = list(reader.fieldnames or [])
    if not fieldnames:
        return [], 0, "Labeled CSV is empty or has no header row."

    smiles_col = _find_column(fieldnames, _SMILES_HEADERS)
    if smiles_col is None:
        return (
            [],
            0,
            f"Labeled CSV has no SMILES column (found: {', '.join(fieldnames)}).",
        )

    id_col = _find_column(fieldnames, _ID_HEADERS)
    if label_column:
        lbl_col = _find_column(fieldnames, (label_column.strip().lower(),))
        if lbl_col is None:
            return (
                [],
                0,
                f"Column '{label_column}' not found in labeled CSV (available: {', '.join(fieldnames)}).",
            )
    else:
        lbl_col = _find_column(fieldnames, _LABEL_HEADERS)

    cont_col = _find_column(fieldnames, _CONTINUOUS_HEADERS)
    eval_col = (
        _find_column(fieldnames, (score_column.strip().lower(),))
        if score_column
        else None
    )

    rows: list[dict[str, Any]] = []
    skipped_undetermined = 0
    for idx, row in enumerate(reader, start=1):
        smi = (row.get(smiles_col) or "").strip()
        if not smi:
            continue
        mol_id = (row.get(id_col) or f"row_{idx}").strip() if id_col else f"row_{idx}"
        cont_val = _parse_float(row.get(cont_col)) if cont_col else None

        active: Optional[bool] = None
        if lbl_col is not None:
            active = _parse_bool_label(row.get(lbl_col))
        if active is None and cont_val is not None and lbl_col is None:
            # Numeric pActivity fallback when CSV has pactivity/pic50 but no boolean label column
            bound = (row.get("bound") or "exact").strip().lower()
            if bound == "exact":
                active = cont_val >= pactivity_threshold
            elif bound == "lower" and cont_val >= pactivity_threshold:
                active = True
            elif bound == "upper" and cont_val < pactivity_threshold:
                active = False

        if active is None:
            skipped_undetermined += 1
            continue

        eval_score = _parse_float(row.get(eval_col)) if eval_col else None
        rows.append(
            {
                "id": mol_id,
                "smiles": smi,
                "active": active,
                "continuous": cont_val,
                "eval_score": eval_score,
            }
        )

    if not rows:
        return (
            [],
            skipped_undetermined,
            "No rows with determined active/inactive labels found in CSV.",
        )
    return rows, skipped_undetermined, None


def _format_metrics_block(title: str, metrics: dict[str, Any]) -> list[str]:
    lines = [title]
    auc = metrics.get("roc_auc")
    if auc is not None:
        verdict = (
            "BEATS CHANCE (95% CI > 0.5)"
            if metrics.get("beats_chance")
            else ("INVERTED (95% CI < 0.5)" if metrics.get("inverted") else "overlaps 0.5")
        )
        lines.append(
            f"  ROC-AUC:      {auc:.3f} [{metrics['auc_ci_low']:.3f}, {metrics['auc_ci_high']:.3f}] — {verdict}"
        )
    else:
        lines.append("  ROC-AUC:      n/a")

    bed = metrics.get("bedroc_20")
    ef5 = metrics.get("ef_5pct")
    ef1 = metrics.get("ef_1pct")
    pk = metrics.get("precision_at_k")
    lines.append(
        f"  Early enrich: BEDROC(a=20)={bed:.3f}" if bed is not None else "  Early enrich: BEDROC=n/a"
    )
    if ef5 is not None and ef1 is not None:
        lines.append(
            f"  Enrichment:   EF@1%={ef1:.2f}x (top {metrics['ef_1pct_n']}), "
            f"EF@5%={ef5:.2f}x (top {metrics['ef_5pct_n']}), "
            f"P@{metrics['k']}={pk:.2f}"
        )
    if metrics.get("spearman_rho") is not None:
        lines.append(
            f"  Magnitude:    Spearman rho={metrics['spearman_rho']:+.3f} (n={metrics['spearman_n']})"
        )
    if metrics.get("warning"):
        lines.append(f"  Note:         {metrics['warning']}")
    return lines


class RankByLabeledActivesTool(ContainerTool):
    """Rank candidate molecules against labeled actives/inactives and validate enrichment."""

    @property
    def name(self) -> str:
        return "rank_by_labeled_actives"

    @property
    def summary_template(self) -> str:
        return "Ranking candidates against labeled SAR set..."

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
                "name": "rank_by_labeled_actives",
                "description": (
                    "Score candidates against labeled actives/inactives via Morgan k-NN "
                    "similarity (`sar_score`), run leave-one-out CV (ROC-AUC + 95% CI, "
                    "BEDROC, EF@1%/5%, Precision@k), optionally test whether an existing "
                    "score (`evaluate_score_column`) enriches for actives, and record "
                    "`sar_score` in the Candidate Ledger."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "labeled_csv_ref": {
                            "type": "string",
                            "description": "Labeled CSV ref (e.g. from chembl_search).",
                            "x-aevom-reference": {"data_type": "csv"},
                        },
                        "actives": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Inline known active SMILES.",
                        },
                        "inactives": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Inline known inactive SMILES.",
                        },
                        "candidates": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Candidate SMILES to rank (defaults to session Candidate Ledger).",
                        },
                        "candidates_csv_ref": {
                            "type": "string",
                            "description": "CSV ref of candidates to rank.",
                            "x-aevom-reference": {"data_type": "csv"},
                        },
                        "candidates_sdf_ref": {
                            "type": "string",
                            "description": "SDF ref of candidates to rank.",
                            "x-aevom-reference": {"data_type": "sdf"},
                        },
                        "label_column": {
                            "type": "string",
                            "description": "Label column override in labeled_csv_ref.",
                        },
                        "pactivity_threshold": {
                            "type": "number",
                            "description": "pActivity cutoff when deriving labels from numeric CSV (default 6.0).",
                        },
                        "evaluate_score_column": {
                            "type": "string",
                            "description": "Score name (e.g. 'affinity_kcal_mol', 'pic50') to grade for active enrichment.",
                        },
                        "k": {
                            "type": "integer",
                            "description": "Nearest neighbors per class (default 1 = ligand-nn).",
                        },
                    },
                    "required": [],
                },
            },
        }

    async def _read_csv_text(self, ref: str, label: str) -> tuple[Optional[str], Optional[str]]:
        if self._storage is None:
            return None, "Storage service not available."
        try:
            content = await self._storage.retrieve(ref)
            return content.decode("utf-8"), None
        except InvalidReferenceError:
            return None, f"Invalid {label} reference: '{ref}'."
        except ArtifactNotFoundError:
            return None, f"{label.capitalize()} '{ref}' was not found in storage."

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        labeled_csv_ref = (arguments.get("labeled_csv_ref") or "").strip()
        inline_actives = arguments.get("actives") or []
        inline_inactives = arguments.get("inactives") or []
        inline_candidates = arguments.get("candidates") or []
        candidates_csv_ref = (arguments.get("candidates_csv_ref") or "").strip()
        candidates_sdf_ref = (arguments.get("candidates_sdf_ref") or "").strip()
        label_column = (arguments.get("label_column") or "").strip() or None
        eval_score_col = (arguments.get("evaluate_score_column") or "").strip() or None

        try:
            pactivity_threshold = float(arguments.get("pactivity_threshold", 6.0))
        except (TypeError, ValueError):
            return ToolResult.invalid_arguments("`pactivity_threshold` must be a number.")

        try:
            k = int(arguments.get("k", 1))
        except (TypeError, ValueError):
            return ToolResult.invalid_arguments("`k` must be an integer between 1 and 50.")
        if k < 1 or k > 50:
            return ToolResult.invalid_arguments("`k` must be between 1 and 50.")

        # 1. Assemble labeled set
        labeled_rows: list[dict[str, Any]] = []
        skipped_undetermined = 0
        if labeled_csv_ref:
            csv_text, err = await self._read_csv_text(labeled_csv_ref, "labeled_csv_ref")
            if err:
                return ToolResult.error(err)
            parsed_rows, skipped_undetermined, parse_err = parse_labeled_csv(
                csv_text or "",
                label_column=label_column,
                pactivity_threshold=pactivity_threshold,
                score_column=eval_score_col,
            )
            if parse_err:
                return ToolResult.error(parse_err)
            labeled_rows.extend(parsed_rows)

        if isinstance(inline_actives, list):
            for i, smi in enumerate(inline_actives, start=1):
                if isinstance(smi, str) and smi.strip():
                    labeled_rows.append(
                        {
                            "id": f"active_{i}",
                            "smiles": smi.strip(),
                            "active": True,
                            "continuous": None,
                            "eval_score": None,
                        }
                    )
        if isinstance(inline_inactives, list):
            for i, smi in enumerate(inline_inactives, start=1):
                if isinstance(smi, str) and smi.strip():
                    labeled_rows.append(
                        {
                            "id": f"inactive_{i}",
                            "smiles": smi.strip(),
                            "active": False,
                            "continuous": None,
                            "eval_score": None,
                        }
                    )

        if not labeled_rows:
            return ToolResult.invalid_arguments(
                "Provide a labeled reference set via `labeled_csv_ref` (e.g. from "
                "`chembl_search`) or inline `actives` (and optional `inactives`) SMILES."
            )
        if not any(r["active"] for r in labeled_rows):
            return ToolResult.error(
                "The labeled set contains zero active molecules (`active=true`). "
                "Lower `pactivity_threshold` or supply at least one known active."
            )

        # 2. Assemble query candidates
        query_candidates: list[dict[str, str]] = []
        seen_query_smiles: set[str] = set()
        skipped_sdf_notes: list[str] = []

        def _add_candidate(cid: str, smi: str) -> None:
            s = smi.strip()
            if s and s not in seen_query_smiles:
                seen_query_smiles.add(s)
                query_candidates.append({"id": cid, "smiles": s})

        if isinstance(inline_candidates, list):
            for i, smi in enumerate(inline_candidates, start=1):
                if isinstance(smi, str):
                    _add_candidate(f"cand_{i}", smi)

        if candidates_csv_ref:
            c_text, err = await self._read_csv_text(candidates_csv_ref, "candidates_csv_ref")
            if err:
                return ToolResult.error(err)
            reader = csv.DictReader(io.StringIO(c_text or ""))
            fnames = list(reader.fieldnames or [])
            smi_col = _find_column(fnames, _SMILES_HEADERS)
            id_col = _find_column(fnames, _ID_HEADERS)
            if smi_col is None:
                return ToolResult.error(
                    f"candidates_csv_ref '{candidates_csv_ref}' has no SMILES column."
                )
            for idx, row in enumerate(reader, start=1):
                cid = (row.get(id_col) or f"csv_{idx}").strip() if id_col else f"csv_{idx}"
                _add_candidate(cid, row.get(smi_col) or "")

        if candidates_sdf_ref:
            if self._storage is None:
                return ToolResult.error("Storage service not available.")
            try:
                pairs, skipped_sdf_notes = await sdf_record_smiles(
                    self._storage, candidates_sdf_ref
                )
            except (InvalidReferenceError, ArtifactNotFoundError, ValueError) as exc:
                return ToolResult.error(str(exc))
            for smi, rec_ref in pairs:
                _add_candidate(rec_ref, smi)

        ledger_rows = await load_candidates()
        auto_from_ledger = False
        if not query_candidates and ledger_rows:
            auto_from_ledger = True
            for idx, row in enumerate(ledger_rows, start=1):
                smi = str(row.get("smiles") or "").strip()
                _add_candidate(f"ledger_{idx}", smi)

        # 3. Call RDKit /sar-rank
        try:
            service_resp = await self._call_service(
                endpoint="/sar-rank",
                method="POST",
                json_data={
                    "labeled": [
                        {"id": r["id"], "smiles": r["smiles"], "active": r["active"]}
                        for r in labeled_rows
                    ],
                    "candidates": query_candidates,
                    "k": k,
                },
                timeout=60.0,
            )
        except Exception as exc:
            logger.exception("RDKit /sar-rank call failed")
            return ToolResult.error(f"Failed to contact RDKit SAR service: {exc}")

        if not service_resp.get("success"):
            return ToolResult.error(
                service_resp.get("error") or "RDKit SAR ranking failed."
            )

        # 4. Compute LOO CV enrichment metrics on the labeled reference set
        loo_results = service_resp.get("loo_results") or []
        cont_by_id = {r["id"]: r.get("continuous") for r in labeled_rows}
        usable_loo = [r for r in loo_results if r.get("loo_score") is not None]
        loo_metrics: Optional[dict[str, Any]] = None
        if usable_loo:
            loo_metrics = evaluate_ranking(
                predicted=[float(r["loo_score"]) for r in usable_loo],
                positive=[bool(r["active"]) for r in usable_loo],
                continuous_targets=[cont_by_id.get(r["id"]) for r in usable_loo],
            )

        # 5. Optional evaluation of an existing score column (CSV or Candidate Ledger)
        external_score_metrics: Optional[dict[str, Any]] = None
        if eval_score_col:
            ledger_score_by_smi: dict[str, float] = {}
            for lrow in ledger_rows:
                lsmi = str(lrow.get("smiles") or "").strip()
                for bucket in ("scores", "properties"):
                    bdict = lrow.get(bucket)
                    if isinstance(bdict, dict) and eval_score_col in bdict:
                        val = _parse_float(bdict[eval_score_col])
                        if val is not None:
                            ledger_score_by_smi[lsmi] = val
                            break

            lower_better = is_lower_better(eval_score_col)
            ext_pred: list[float] = []
            ext_pos: list[bool] = []
            ext_cont: list[Optional[float]] = []
            for r in labeled_rows:
                raw_val = r.get("eval_score")
                if raw_val is None:
                    raw_val = ledger_score_by_smi.get(r["smiles"])
                if raw_val is None:
                    continue
                oriented = -float(raw_val) if lower_better else float(raw_val)
                ext_pred.append(oriented)
                ext_pos.append(bool(r["active"]))
                ext_cont.append(r.get("continuous"))

            external_score_metrics = evaluate_ranking(
                predicted=ext_pred,
                positive=ext_pos,
                continuous_targets=ext_cont,
            )
            external_score_metrics["score_column"] = eval_score_col
            external_score_metrics["lower_is_better"] = lower_better

        # 6. Record ranked candidates into Candidate Ledger & store CSV if storage present
        candidate_results = service_resp.get("candidate_results") or []
        sar_scores_map: dict[str, dict[str, float]] = {}
        for item in candidate_results:
            can_smi = item["smiles"]
            score_bundle: dict[str, float] = {
                "sar_score": float(item["sar_score"]),
                "active_tanimoto": float(item["max_active_tanimoto"]),
            }
            if item.get("max_inactive_tanimoto") is not None:
                score_bundle["inactive_tanimoto"] = float(item["max_inactive_tanimoto"])
            sar_scores_map[can_smi] = score_bundle
            await store_candidate(
                smiles=can_smi,
                origin="rank_by_labeled_actives",
                scores=score_bundle,
            )

        csv_ref: Optional[str] = None
        if self._storage is not None and (candidate_results or usable_loo):
            buf = io.StringIO()
            writer = csv.writer(buf)
            if candidate_results:
                writer.writerow(
                    [
                        "rank",
                        "id",
                        "smiles",
                        "sar_score",
                        "max_active_tanimoto",
                        "max_inactive_tanimoto",
                        "nearest_active_id",
                        "in_labeled_set",
                        "known_active",
                    ]
                )
                for rank_idx, item in enumerate(candidate_results, start=1):
                    writer.writerow(
                        [
                            rank_idx,
                            item["id"],
                            item["smiles"],
                            f"{item['sar_score']:.4f}",
                            f"{item['max_active_tanimoto']:.4f}",
                            ""
                            if item.get("max_inactive_tanimoto") is None
                            else f"{item['max_inactive_tanimoto']:.4f}",
                            item.get("nearest_active_id") or "",
                            str(bool(item.get("in_labeled_set"))).lower(),
                            ""
                            if item.get("known_active") is None
                            else str(bool(item["known_active"])).lower(),
                        ]
                    )
            else:
                writer.writerow(
                    [
                        "id",
                        "smiles",
                        "active",
                        "loo_sar_score",
                        "max_active_tanimoto",
                        "max_inactive_tanimoto",
                    ]
                )
                for item in sorted(
                    usable_loo, key=lambda x: -float(x["loo_score"])
                ):
                    writer.writerow(
                        [
                            item["id"],
                            item["smiles"],
                            str(bool(item["active"])).lower(),
                            f"{item['loo_score']:.4f}",
                            f"{item['max_active_tanimoto']:.4f}",
                            f"{item['max_inactive_tanimoto']:.4f}",
                        ]
                    )

            csv_ref = await self._storage.store(
                data_type="csv",
                content=buf.getvalue().encode("utf-8"),
                metadata={
                    "mode": service_resp.get("mode"),
                    "k": k,
                    "num_labeled": service_resp.get("num_labeled_valid", 0),
                    "num_candidates": len(candidate_results),
                },
                description="SAR ranking results (rank_by_labeled_actives)",
            )

        # 7. Format human/LLM-readable report
        lines: list[str] = []
        if csv_ref:
            lines.append(
                format_storage_message(
                    data_type="csv",
                    reference=csv_ref,
                    source_description=(
                        f"SAR ranking ({len(candidate_results)} candidates against "
                        f"{service_resp.get('num_actives', 0)} actives / "
                        f"{service_resp.get('num_inactives', 0)} inactives)"
                    ),
                    accepting_tools=["python_execute", "submit_artifact"],
                )
            )
            lines.append("")

        lines.append(
            f"Reference SAR set: {service_resp.get('num_labeled_valid', 0)} valid molecules "
            f"({service_resp.get('num_actives', 0)} active, "
            f"{service_resp.get('num_inactives', 0)} inactive"
            + (
                f", {skipped_undetermined} undetermined bounds skipped"
                if skipped_undetermined
                else ""
            )
            + f"), Morgan r=2 2048-bit {k}-NN ({service_resp.get('mode')})."
        )

        if loo_metrics is not None:
            lines.append("")
            lines.extend(
                _format_metrics_block(
                    "Leave-One-Out Cross-Validation (ligand-nn baseline on labeled set):",
                    loo_metrics,
                )
            )

        if external_score_metrics is not None:
            direction_note = (
                "lower is better"
                if external_score_metrics.get("lower_is_better")
                else "higher is better"
            )
            lines.append("")
            lines.extend(
                _format_metrics_block(
                    f"Enrichment of '{eval_score_col}' ({direction_note}, n={external_score_metrics['scored']}):",
                    external_score_metrics,
                )
            )

        if candidate_results:
            lines.append("")
            src_note = (
                " (auto-loaded from session Candidate Ledger)"
                if auto_from_ledger
                else ""
            )
            lines.append(
                f"Top ranked candidates{src_note} (higher `sar_score` = more active-like; "
                f"recorded in Candidate Ledger under `sar_score`):"
            )
            lines.append("  rank  id            sar_score  act_Tan  inact_Tan  nearest_active  smiles")
            for idx, item in enumerate(candidate_results[:15], start=1):
                inact_str = (
                    "-"
                    if item.get("max_inactive_tanimoto") is None
                    else f"{item['max_inactive_tanimoto']:.3f}"
                )
                smi_disp = (
                    item["smiles"]
                    if len(item["smiles"]) <= 38
                    else item["smiles"][:35] + "..."
                )
                known_tag = (
                    " [known active]"
                    if item.get("known_active") is True
                    else (" [known inactive]" if item.get("known_active") is False else "")
                )
                lines.append(
                    f"  {idx:>4}  {item['id']:<12}  {item['sar_score']:>+9.4f}  "
                    f"{item['max_active_tanimoto']:>7.3f}  {inact_str:>9}  "
                    f"{str(item.get('nearest_active_id') or '-'):<14}  {smi_disp}{known_tag}"
                )
            if len(candidate_results) > 15:
                lines.append(
                    f"  ... and {len(candidate_results) - 15} more in {csv_ref or 'results'}."
                )

        if skipped_sdf_notes:
            lines.append("")
            lines.append(
                "Skipped unreadable SDF records: " + "; ".join(skipped_sdf_notes[:5])
            )

        metadata: dict[str, Any] = {
            "mode": service_resp.get("mode"),
            "k": k,
            "num_labeled": service_resp.get("num_labeled_valid", 0),
            "num_actives": service_resp.get("num_actives", 0),
            "num_inactives": service_resp.get("num_inactives", 0),
            "num_candidates": len(candidate_results),
            "loo_metrics": loo_metrics,
            "evaluated_score_metrics": external_score_metrics,
            "sar_predictions": sar_scores_map,
        }
        if loo_metrics and loo_metrics.get("roc_auc") is not None:
            metadata["loo_roc_auc"] = loo_metrics["roc_auc"]

        if csv_ref:
            return ToolResult.data_reference(
                reference=csv_ref,
                data_type="csv",
                message="\n".join(lines),
                metadata=metadata,
            )
        return ToolResult.text("\n".join(lines), metadata=metadata)
