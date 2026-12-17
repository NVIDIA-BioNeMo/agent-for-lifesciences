# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ChEMBL bioactivity retrieval and reduction tool.

Promotes the curation and reduction rules from ``scripts/assets/_chembl.py`` into
a first-class tool so the agent can fetch measured IC50 / Ki / Kd bioactivities
and selectivity pairs interactively, storing a clean one-row-per-compound CSV
ready for ``rank_by_labeled_actives`` and ``python_execute``.

Three reduction invariants govern every returned row:
1. **Exact readings beat bounds:** a compound with one ``IC50 = 40 nM`` and three
   ``IC50 > 10000 nM`` binds; the bounds come from screens that stopped early.
2. **Median, not mean:** transcription outliers move a mean by log units; the
   median in pActivity (``-log10(M) = 9 - log10(nM)``) resists them.
3. **Censored readings are preserved:** ``IC50 > 10 uM`` (``pActivity <= 5.0``)
   settles inactivity against a ``pActivity >= 6.0`` cutoff and supplies most of
   the negative class needed for SAR ranking and selectivity checks.
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import math
import statistics
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Optional

import httpx

from api.storage import format_storage_message

from .base import BaseTool, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)

CHEMBL_BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"
DEFAULT_PAGE_SIZE = 500
DEFAULT_MAX_READINGS = 1000
MAX_READINGS_CEILING = 3000
DEFAULT_PACTIVITY_THRESHOLD = 6.0  # 1 uM
DEFAULT_SELECTIVITY_LOG_RATIO = 1.0  # 10-fold selectivity

ENDPOINTS: tuple[str, ...] = ("IC50", "Ki", "Kd")
COMPARABLE_FAMILY: dict[str, str] = {"IC50": "IC50", "Ki": "Ki/Kd", "Kd": "Ki/Kd"}

# Concentration relation -> direction on pActivity (-log10 molar):
# "IC50 > 10 uM" means pActivity <= 5.0 ("upper" bound on pActivity).
RELATIONS: dict[str, Literal["exact", "upper", "lower"]] = {
    "=": "exact",
    "~": "exact",
    ">": "upper",
    ">=": "upper",
    "<": "lower",
    "<=": "lower",
}

BoundKind = Literal["exact", "upper", "lower"]


@dataclass(frozen=True)
class Reading:
    """One usable ChEMBL binding measurement in pActivity units."""

    molecule_chembl_id: str
    smiles: str
    endpoint: str
    value: float
    bound: BoundKind
    assay_chembl_id: str
    document_chembl_id: str


@dataclass(frozen=True)
class ReducedActivity:
    """One reduced measurement for a (molecule, endpoint family) pair."""

    molecule_chembl_id: str
    smiles: str
    value: float
    bound: BoundKind
    endpoint: str
    readings: int
    spread: Optional[float]
    assay_chembl_id: str


@dataclass(frozen=True)
class ResolvedTarget:
    """Resolved ChEMBL target metadata."""

    target_chembl_id: str
    pref_name: str
    organism: str
    target_type: str
    alternatives: tuple[str, ...] = ()


def p_activity(nanomolar: float) -> float:
    """Convert concentration in nM to pActivity (-log10 molar)."""
    return 9.0 - math.log10(nanomolar)


def p_activity_to_nm(pactivity: float) -> float:
    """Convert pActivity (-log10 molar) back to concentration in nM."""
    return 10.0 ** (9.0 - pactivity)


def parse_activity_row(
    row: dict[str, Any],
    allowed_families: Optional[set[str]] = None,
) -> Optional[Reading]:
    """Validate and convert one raw ChEMBL activity record."""
    if row.get("data_validity_comment"):
        return None
    smiles = (row.get("canonical_smiles") or "").strip()
    mol_id = (row.get("molecule_chembl_id") or "").strip()
    if not smiles or not mol_id:
        return None
    bound = RELATIONS.get((row.get("standard_relation") or "").strip())
    if bound is None:
        return None
    if (row.get("standard_units") or "").strip() != "nM":
        return None
    try:
        nanomolar = float(row["standard_value"])
    except (TypeError, ValueError, KeyError):
        return None
    if not (1e-4 < nanomolar < 1e9):
        return None
    family = COMPARABLE_FAMILY.get((row.get("standard_type") or "").strip())
    if family is None:
        return None
    if allowed_families is not None and family not in allowed_families:
        return None
    return Reading(
        molecule_chembl_id=mol_id,
        smiles=smiles,
        endpoint=family,
        value=round(p_activity(nanomolar), 3),
        bound=bound,
        assay_chembl_id=(row.get("assay_chembl_id") or "").strip(),
        document_chembl_id=(row.get("document_chembl_id") or "").strip(),
    )


def reduce_readings(
    readings: Iterable[Reading],
) -> dict[tuple[str, str], ReducedActivity]:
    """Reduce multiple readings to one activity per (molecule, endpoint family)."""
    grouped: dict[tuple[str, str], list[Reading]] = {}
    smiles_by_mol: dict[str, str] = {}
    for r in readings:
        grouped.setdefault((r.molecule_chembl_id, r.endpoint), []).append(r)
        smiles_by_mol.setdefault(r.molecule_chembl_id, r.smiles)

    reduced: dict[tuple[str, str], ReducedActivity] = {}
    for (mol_id, endpoint), group in grouped.items():
        exact = [r for r in group if r.bound == "exact"]
        chosen = exact or group
        vals = [r.value for r in chosen]
        if exact:
            bound: BoundKind = "exact"
            spread = round(max(vals) - min(vals), 3) if len(vals) > 1 else None
            val = round(statistics.median(vals), 3)
        else:
            # Prefer upper bounds (weak/inactive screens) if mixed censored bounds exist;
            # summarize multiple censored readings by the most permissive bound.
            uppers = [r.value for r in chosen if r.bound == "upper"]
            if uppers:
                bound = "upper"
                val = round(max(uppers), 3)
            else:
                bound = "lower"
                val = round(min(vals), 3)
            spread = None
        reduced[(mol_id, endpoint)] = ReducedActivity(
            molecule_chembl_id=mol_id,
            smiles=smiles_by_mol[mol_id],
            value=val,
            bound=bound,
            endpoint=endpoint,
            readings=len(group),
            spread=spread,
            assay_chembl_id=chosen[0].assay_chembl_id,
        )
    return reduced


def collapse_per_molecule(
    reduced: dict[tuple[str, str], ReducedActivity],
) -> list[ReducedActivity]:
    """Select one canonical activity per molecule (preferring exact, then Ki/Kd over IC50)."""
    by_mol: dict[str, list[ReducedActivity]] = {}
    for act in reduced.values():
        by_mol.setdefault(act.molecule_chembl_id, []).append(act)

    out: list[ReducedActivity] = []
    for mol_id in sorted(by_mol):
        candidates = by_mol[mol_id]
        candidates.sort(
            key=lambda a: (
                0 if a.bound == "exact" else 1,
                0 if a.endpoint == "Ki/Kd" else 1,
                -a.readings,
            )
        )
        out.append(candidates[0])
    # Order actives/strongest first
    out.sort(
        key=lambda a: (
            0 if a.bound in ("exact", "lower") else 1,
            -a.value,
            a.molecule_chembl_id,
        )
    )
    return out


def resolve_activity_label(
    value: float,
    bound: BoundKind,
    threshold: float = DEFAULT_PACTIVITY_THRESHOLD,
) -> Optional[bool]:
    """Determine active/inactive label taking censored bounds into account.

    - ``exact``: ``value >= threshold`` -> ``True``, else ``False``.
    - ``lower`` (pActivity >= value): ``True`` if ``value >= threshold``, else ``None``.
    - ``upper`` (pActivity <= value): ``False`` if ``value < threshold``, else ``None``.
    """
    if bound == "exact":
        return value >= threshold
    if bound == "lower":
        return True if value >= threshold else None
    if bound == "upper":
        return False if value < threshold else None
    return None


def resolve_selectivity_label(
    on: ReducedActivity,
    off: ReducedActivity,
    *,
    min_on_pactivity: float = DEFAULT_PACTIVITY_THRESHOLD,
    min_log_ratio: float = DEFAULT_SELECTIVITY_LOG_RATIO,
) -> tuple[Optional[float], Optional[bool]]:
    """Determine (delta_pactivity, is_selective) from matched endpoint families.

    ``delta_pactivity = on.value - off.value`` (positive means stronger on-target).
    Handles censored off-target ``upper`` bounds (e.g. off-target IC50 > 10 uM)
    when they establish at least ``min_log_ratio`` selectivity, and censored
    on-target ``upper`` bounds when they rule out on-target potency.
    """
    delta = round(on.value - off.value, 3)

    # Must first bind on-target above min_on_pactivity
    on_active = resolve_activity_label(on.value, on.bound, min_on_pactivity)
    if on_active is False:
        return (delta if on.bound == "exact" and off.bound == "exact" else None, False)
    if on_active is None:
        return (None, None)

    # On-target is confirmed active (exact or lower >= min_on_pactivity).
    if on.bound in ("exact", "lower") and off.bound in ("exact", "upper"):
        # Minimum guaranteed advantage is on.value - off.value
        if on.value - off.value >= min_log_ratio:
            exact_delta = delta if (on.bound == "exact" and off.bound == "exact") else None
            return (exact_delta, True)

    if on.bound in ("exact", "upper") and off.bound in ("exact", "lower"):
        # Maximum possible advantage is on.value - off.value
        if on.value - off.value < min_log_ratio:
            exact_delta = delta if (on.bound == "exact" and off.bound == "exact") else None
            return (exact_delta, False)

    return (delta if (on.bound == "exact" and off.bound == "exact") else None, None)


class ChEMBLSearchTool(BaseTool):
    """Fetch and reduce measured ChEMBL binding bioactivities into a labeled CSV."""

    RETRIES: int = 3
    BACKOFF_SECONDS: float = 1.0

    @property
    def name(self) -> str:
        return "chembl_search"

    @property
    def summary_template(self) -> str:
        return "Fetching ChEMBL bioactivity data..."

    def format_summary(self, arguments: dict) -> str:
        label = (
            arguments.get("target_chembl_id")
            or arguments.get("uniprot_id")
            or arguments.get("target_query")
            or "target"
        )
        return f"Searching ChEMBL bioactivities for {label}..."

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
                "name": "chembl_search",
                "description": (
                    "Fetch measured binding activities (IC50, Ki, Kd) for a protein "
                    "target from ChEMBL, reduce replicates (exact over censored bounds, "
                    "median pActivity), label actives/inactives, and store a clean CSV "
                    "for `rank_by_labeled_actives` or `aevom.load_csv(csv_ref)`. "
                    "Supply `counter_target_chembl_id` or `counter_uniprot_id` to pair "
                    "matched endpoints across paralogs for selectivity labeling."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_chembl_id": {
                            "type": "string",
                            "description": "ChEMBL target ID (e.g. 'CHEMBL203').",
                        },
                        "uniprot_id": {
                            "type": "string",
                            "description": "UniProt accession (e.g. 'P00533').",
                        },
                        "target_query": {
                            "type": "string",
                            "description": "Gene symbol or protein name (e.g. 'EGFR', 'COX-2').",
                        },
                        "organism": {
                            "type": "string",
                            "description": "Organism filter for target_query (default 'Homo sapiens'; 'any' for all).",
                        },
                        "counter_target_chembl_id": {
                            "type": "string",
                            "description": "Off-target ChEMBL ID for paralog selectivity pairing.",
                        },
                        "counter_uniprot_id": {
                            "type": "string",
                            "description": "Off-target UniProt accession for paralog selectivity pairing.",
                        },
                        "pactivity_threshold": {
                            "type": "number",
                            "description": "pActivity (-log10 M) cutoff for active=true (default 6.0 = 1 uM).",
                        },
                        "min_selectivity_log_ratio": {
                            "type": "number",
                            "description": "Min on-minus-off pActivity for selective=true (default 1.0 = 10-fold).",
                        },
                        "max_readings": {
                            "type": "integer",
                            "description": f"Max raw ChEMBL rows per target (default {DEFAULT_MAX_READINGS}, max {MAX_READINGS_CEILING}).",
                        },
                    },
                    "required": [],
                },
            },
        }

    async def _get_json(
        self,
        client: httpx.AsyncClient,
        path: str,
        params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        url = f"{CHEMBL_BASE_URL}/{path.lstrip('/')}"
        for attempt in range(1, self.RETRIES + 1):
            try:
                resp = await client.get(
                    url,
                    params=params,
                    headers={"Accept": "application/json"},
                )
                resp.raise_for_status()
                return resp.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and status < 500 and status != 429:
                    raise
                if attempt >= self.RETRIES:
                    raise
                await asyncio.sleep(self.BACKOFF_SECONDS * attempt)
        raise AssertionError("unreachable")

    async def _resolve_target(
        self,
        client: httpx.AsyncClient,
        *,
        target_chembl_id: str = "",
        uniprot_id: str = "",
        target_query: str = "",
        organism: str = "Homo sapiens",
    ) -> ResolvedTarget:
        if target_chembl_id:
            cid = target_chembl_id.strip().upper()
            data = await self._get_json(client, f"target/{cid}.json")
            return ResolvedTarget(
                target_chembl_id=data.get("target_chembl_id", cid),
                pref_name=data.get("pref_name") or cid,
                organism=data.get("organism") or "",
                target_type=data.get("target_type") or "",
            )

        if uniprot_id:
            acc = uniprot_id.strip().upper()
            data = await self._get_json(
                client,
                "target.json",
                {"target_components__accession": acc, "limit": 20},
            )
            targets = data.get("targets") or []
            singles = [t for t in targets if t.get("target_type") == "SINGLE PROTEIN"]
            chosen_pool = singles or targets
            if not chosen_pool:
                raise LookupError(
                    f"No ChEMBL target found for UniProt accession '{acc}'."
                )
            chosen = chosen_pool[0]
            alts = tuple(
                f"{t.get('target_chembl_id')} ({t.get('pref_name')})"
                for t in chosen_pool[1:5]
            )
            return ResolvedTarget(
                target_chembl_id=chosen["target_chembl_id"],
                pref_name=chosen.get("pref_name") or acc,
                organism=chosen.get("organism") or "",
                target_type=chosen.get("target_type") or "",
                alternatives=alts,
            )

        q = target_query.strip()
        data = await self._get_json(
            client,
            "target/search.json",
            {"q": q, "limit": 25},
        )
        targets = data.get("targets") or []
        org_norm = (organism or "").strip().lower()
        if org_norm and org_norm not in ("any", "all", "*"):
            org_filtered = [
                t
                for t in targets
                if (t.get("organism") or "").strip().lower() == org_norm
            ]
            if org_filtered:
                targets = org_filtered

        singles = [t for t in targets if t.get("target_type") == "SINGLE PROTEIN"]
        chosen_pool = singles or targets
        if not chosen_pool:
            raise LookupError(
                f"No ChEMBL target matched query '{q}'"
                + (f" for organism '{organism}'." if org_norm else ".")
            )

        q_lower = q.lower()

        def _match_rank(t: dict[str, Any]) -> tuple[int, int]:
            pref = (t.get("pref_name") or "").lower()
            synonyms = {
                str(s.get("component_synonym") or "").lower()
                for comp in (t.get("target_components") or [])
                for s in (comp.get("target_component_synonyms") or [])
                if isinstance(s, dict)
            }
            exact_syn = 0 if (q_lower == pref or q_lower in synonyms) else 1
            substr = 0 if q_lower in pref else 1
            return (exact_syn, substr)

        chosen_pool.sort(key=_match_rank)
        chosen = chosen_pool[0]
        alts = tuple(
            f"{t.get('target_chembl_id')} ({t.get('pref_name')})"
            for t in chosen_pool[1:5]
        )
        return ResolvedTarget(
            target_chembl_id=chosen["target_chembl_id"],
            pref_name=chosen.get("pref_name") or q,
            organism=chosen.get("organism") or "",
            target_type=chosen.get("target_type") or "",
            alternatives=alts,
        )

    async def _fetch_readings(
        self,
        client: httpx.AsyncClient,
        target_chembl_id: str,
        *,
        max_readings: int,
    ) -> tuple[list[Reading], int]:
        readings: list[Reading] = []
        offset = 0
        total_available = 0
        page_size = min(DEFAULT_PAGE_SIZE, max_readings)

        while offset < max_readings:
            payload = await self._get_json(
                client,
                "activity.json",
                {
                    "target_chembl_id": target_chembl_id,
                    "standard_type__in": ",".join(ENDPOINTS),
                    "standard_units": "nM",
                    "assay_type": "B",
                    "limit": min(page_size, max_readings - offset),
                    "offset": offset,
                },
            )
            rows = payload.get("activities") or []
            for row in rows:
                parsed = parse_activity_row(row)
                if parsed is not None:
                    readings.append(parsed)

            meta = payload.get("page_meta") or {}
            total_available = int(meta.get("total_count") or len(rows))
            offset += len(rows)
            if not rows or offset >= total_available or offset >= max_readings:
                break
            await asyncio.sleep(0.05)

        return readings, total_available

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        target_chembl_id = (arguments.get("target_chembl_id") or "").strip()
        uniprot_id = (arguments.get("uniprot_id") or "").strip()
        target_query = (arguments.get("target_query") or "").strip()
        organism = (arguments.get("organism") or "Homo sapiens").strip()
        counter_chembl_id = (arguments.get("counter_target_chembl_id") or "").strip()
        counter_uniprot_id = (arguments.get("counter_uniprot_id") or "").strip()

        if not (target_chembl_id or uniprot_id or target_query):
            return ToolResult.invalid_arguments(
                "Provide one of `target_chembl_id` (e.g. 'CHEMBL203'), "
                "`uniprot_id` (e.g. 'P00533'), or `target_query` (e.g. 'EGFR')."
            )

        if self._storage is None:
            return ToolResult.error("Storage service not available.")

        try:
            threshold = float(
                arguments.get("pactivity_threshold", DEFAULT_PACTIVITY_THRESHOLD)
            )
        except (TypeError, ValueError):
            return ToolResult.invalid_arguments(
                "`pactivity_threshold` must be a number (e.g. 6.0 for 1 uM)."
            )

        try:
            min_sel_ratio = float(
                arguments.get(
                    "min_selectivity_log_ratio", DEFAULT_SELECTIVITY_LOG_RATIO
                )
            )
        except (TypeError, ValueError):
            return ToolResult.invalid_arguments(
                "`min_selectivity_log_ratio` must be a number (e.g. 1.0 for 10-fold)."
            )

        try:
            max_readings = int(arguments.get("max_readings", DEFAULT_MAX_READINGS))
        except (TypeError, ValueError):
            max_readings = DEFAULT_MAX_READINGS
        max_readings = max(50, min(max_readings, MAX_READINGS_CEILING))

        has_counter = bool(counter_chembl_id or counter_uniprot_id)

        try:
            async with httpx.AsyncClient(timeout=35.0) as client:
                target = await self._resolve_target(
                    client,
                    target_chembl_id=target_chembl_id,
                    uniprot_id=uniprot_id,
                    target_query=target_query,
                    organism=organism,
                )
                on_readings, on_total = await self._fetch_readings(
                    client, target.target_chembl_id, max_readings=max_readings
                )

                counter_target: Optional[ResolvedTarget] = None
                off_readings: list[Reading] = []
                off_total = 0
                if has_counter:
                    counter_target = await self._resolve_target(
                        client,
                        target_chembl_id=counter_chembl_id,
                        uniprot_id=counter_uniprot_id,
                        organism=organism,
                    )
                    off_readings, off_total = await self._fetch_readings(
                        client,
                        counter_target.target_chembl_id,
                        max_readings=max_readings,
                    )
        except LookupError as exc:
            return ToolResult.text(str(exc), metadata={"num_compounds": 0})
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return ToolResult.text(
                    f"ChEMBL target not found (HTTP 404). Check the ID or search with `target_query`.",
                    metadata={"num_compounds": 0},
                )
            logger.warning("ChEMBL HTTP error: %s", exc)
            return ToolResult.error(
                f"ChEMBL API returned HTTP {exc.response.status_code}."
            )
        except httpx.HTTPError as exc:
            logger.warning("ChEMBL transport error: %s", exc)
            return ToolResult.error(f"Network error contacting ChEMBL: {exc}")

        on_reduced = reduce_readings(on_readings)
        if not on_reduced:
            return ToolResult.text(
                f"No usable binding activities (IC50/Ki/Kd in nM, assay_type='B') "
                f"found in ChEMBL for {target.target_chembl_id} ({target.pref_name}).",
                metadata={
                    "target_chembl_id": target.target_chembl_id,
                    "target_name": target.pref_name,
                    "num_compounds": 0,
                },
            )

        if has_counter and counter_target is not None:
            return await self._build_selectivity_result(
                target=target,
                counter_target=counter_target,
                on_reduced=on_reduced,
                off_reduced=reduce_readings(off_readings),
                on_total=on_total,
                off_total=off_total,
                threshold=threshold,
                min_sel_ratio=min_sel_ratio,
            )

        return await self._build_single_target_result(
            target=target,
            on_reduced=on_reduced,
            on_total=on_total,
            raw_count=len(on_readings),
            threshold=threshold,
        )

    async def _build_single_target_result(
        self,
        *,
        target: ResolvedTarget,
        on_reduced: dict[tuple[str, str], ReducedActivity],
        on_total: int,
        raw_count: int,
        threshold: float,
    ) -> ToolResult:
        compounds = collapse_per_molecule(on_reduced)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "molecule_chembl_id",
                "smiles",
                "pactivity",
                "value_nm",
                "bound",
                "endpoint",
                "readings",
                "spread",
                "active",
                "assay_chembl_id",
            ]
        )

        n_active = 0
        n_inactive = 0
        n_undetermined = 0
        preview_rows: list[str] = []

        for comp in compounds:
            label = resolve_activity_label(comp.value, comp.bound, threshold)
            if label is True:
                n_active += 1
                label_str = "true"
            elif label is False:
                n_inactive += 1
                label_str = "false"
            else:
                n_undetermined += 1
                label_str = ""

            nm = round(p_activity_to_nm(comp.value), 3)
            writer.writerow(
                [
                    comp.molecule_chembl_id,
                    comp.smiles,
                    f"{comp.value:.3f}",
                    f"{nm:.3g}",
                    comp.bound,
                    comp.endpoint,
                    comp.readings,
                    "" if comp.spread is None else f"{comp.spread:.3f}",
                    label_str,
                    comp.assay_chembl_id,
                ]
            )
            if len(preview_rows) < 10:
                rel = "=" if comp.bound == "exact" else ("<=" if comp.bound == "upper" else ">=")
                verdict = "ACTIVE" if label is True else ("inactive" if label is False else "censored")
                preview_rows.append(
                    f"  {comp.molecule_chembl_id:<13}  pAct {rel} {comp.value:5.2f} "
                    f"({nm:>8.3g} nM, {comp.endpoint:<5}, n={comp.readings})  [{verdict}]"
                )

        metadata: dict[str, Any] = {
            "source": "chembl",
            "target_chembl_id": target.target_chembl_id,
            "target_name": target.pref_name,
            "organism": target.organism,
            "target_type": target.target_type,
            "pactivity_threshold": threshold,
            "raw_readings_usable": raw_count,
            "raw_readings_total": on_total,
            "num_compounds": len(compounds),
            "num_actives": n_active,
            "num_inactives": n_inactive,
            "num_undetermined": n_undetermined,
        }

        csv_ref = await self._storage.store(
            data_type="csv",
            content=buf.getvalue().encode("utf-8"),
            metadata=metadata,
            description=f"ChEMBL bioactivities for {target.pref_name} ({target.target_chembl_id})",
        )

        storage_msg = format_storage_message(
            data_type="csv",
            reference=csv_ref,
            source_description=(
                f"ChEMBL binding activities for {target.pref_name} "
                f"({target.target_chembl_id}, {len(compounds)} compounds)"
            ),
            accepting_tools=["rank_by_labeled_actives", "python_execute"],
        )

        lines = [
            storage_msg,
            "",
            f"Target: {target.pref_name} ({target.target_chembl_id}, {target.organism or 'unspecified'}, {target.target_type})",
            f"Compounds: {len(compounds)} reduced from {raw_count} usable readings (of {on_total} total in ChEMBL)",
            f"Labels at pActivity >= {threshold:.2f} ({p_activity_to_nm(threshold):.3g} nM): "
            f"{n_active} active, {n_inactive} inactive, {n_undetermined} undetermined censored bounds",
        ]
        if target.alternatives:
            lines.append(
                "Other matching targets: " + ", ".join(target.alternatives)
            )
        if preview_rows:
            lines.append("")
            lines.append("Top compounds by pActivity:")
            lines.extend(preview_rows)

        return ToolResult.data_reference(
            reference=csv_ref,
            data_type="csv",
            message="\n".join(lines),
            metadata=metadata,
        )

    async def _build_selectivity_result(
        self,
        *,
        target: ResolvedTarget,
        counter_target: ResolvedTarget,
        on_reduced: dict[tuple[str, str], ReducedActivity],
        off_reduced: dict[tuple[str, str], ReducedActivity],
        on_total: int,
        off_total: int,
        threshold: float,
        min_sel_ratio: float,
    ) -> ToolResult:
        # Join on matching (molecule_chembl_id, endpoint) so IC50 is never ratioed against Ki/Kd.
        paired_by_mol: dict[str, tuple[ReducedActivity, ReducedActivity]] = {}
        for (mol_id, endpoint), on_act in sorted(on_reduced.items()):
            off_act = off_reduced.get((mol_id, endpoint))
            if off_act is None:
                continue
            existing = paired_by_mol.get(mol_id)
            if existing is None or (
                existing[0].endpoint != "Ki/Kd" and endpoint == "Ki/Kd"
            ):
                paired_by_mol[mol_id] = (on_act, off_act)

        if not paired_by_mol:
            return ToolResult.text(
                f"No compounds measured on the same endpoint family (IC50 or Ki/Kd) "
                f"across both {target.target_chembl_id} ({target.pref_name}) and "
                f"{counter_target.target_chembl_id} ({counter_target.pref_name}) "
                f"within the fetched pages (try raising `max_readings`).",
                metadata={
                    "target_chembl_id": target.target_chembl_id,
                    "counter_target_chembl_id": counter_target.target_chembl_id,
                    "num_compounds": 0,
                },
            )

        ordered_pairs = sorted(
            paired_by_mol.values(),
            key=lambda pair: -(pair[0].value - pair[1].value),
        )

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "molecule_chembl_id",
                "smiles",
                "pactivity",
                "bound",
                "counter_pactivity",
                "counter_bound",
                "delta_pactivity",
                "endpoint",
                "active",
                "selective",
            ]
        )

        n_selective = 0
        n_nonselective = 0
        n_undetermined = 0
        preview_rows: list[str] = []

        for on_act, off_act in ordered_pairs:
            exact_delta, sel_label = resolve_selectivity_label(
                on_act,
                off_act,
                min_on_pactivity=threshold,
                min_log_ratio=min_sel_ratio,
            )
            if sel_label is True:
                n_selective += 1
                sel_str = "true"
            elif sel_label is False:
                n_nonselective += 1
                sel_str = "false"
            else:
                n_undetermined += 1
                sel_str = ""

            raw_delta = round(on_act.value - off_act.value, 3)
            writer.writerow(
                [
                    on_act.molecule_chembl_id,
                    on_act.smiles,
                    f"{on_act.value:.3f}",
                    on_act.bound,
                    f"{off_act.value:.3f}",
                    off_act.bound,
                    "" if exact_delta is None else f"{exact_delta:.3f}",
                    on_act.endpoint,
                    sel_str,
                    sel_str,
                ]
            )
            if len(preview_rows) < 10:
                verdict = (
                    "SELECTIVE"
                    if sel_label is True
                    else ("non-selective" if sel_label is False else "censored")
                )
                preview_rows.append(
                    f"  {on_act.molecule_chembl_id:<13}  on {on_act.value:5.2f} ({on_act.bound})  "
                    f"off {off_act.value:5.2f} ({off_act.bound})  d={raw_delta:+5.2f}  [{verdict}]"
                )

        metadata: dict[str, Any] = {
            "source": "chembl",
            "target_chembl_id": target.target_chembl_id,
            "target_name": target.pref_name,
            "counter_target_chembl_id": counter_target.target_chembl_id,
            "counter_target_name": counter_target.pref_name,
            "pactivity_threshold": threshold,
            "min_selectivity_log_ratio": min_sel_ratio,
            "raw_on_total": on_total,
            "raw_off_total": off_total,
            "num_compounds": len(ordered_pairs),
            "num_actives": n_selective,
            "num_inactives": n_nonselective,
            "num_selective": n_selective,
            "num_nonselective": n_nonselective,
            "num_undetermined": n_undetermined,
        }

        csv_ref = await self._storage.store(
            data_type="csv",
            content=buf.getvalue().encode("utf-8"),
            metadata=metadata,
            description=(
                f"ChEMBL selectivity: {target.pref_name} vs {counter_target.pref_name}"
            ),
        )

        storage_msg = format_storage_message(
            data_type="csv",
            reference=csv_ref,
            source_description=(
                f"ChEMBL paired selectivity ({target.pref_name} vs "
                f"{counter_target.pref_name}, {len(ordered_pairs)} compounds)"
            ),
            accepting_tools=["rank_by_labeled_actives", "python_execute"],
        )

        lines = [
            storage_msg,
            "",
            f"On-target:  {target.pref_name} ({target.target_chembl_id})",
            f"Off-target: {counter_target.pref_name} ({counter_target.target_chembl_id})",
            f"Paired compounds (matched endpoint family): {len(ordered_pairs)}",
            f"Selectivity labels (on pAct >= {threshold:.2f}, delta >= {min_sel_ratio:+.2f} log units): "
            f"{n_selective} selective (`active=true`), {n_nonselective} non-selective (`active=false`), "
            f"{n_undetermined} undetermined",
        ]
        if preview_rows:
            lines.append("")
            lines.append("Top paired compounds by delta pActivity:")
            lines.extend(preview_rows)

        return ToolResult.data_reference(
            reference=csv_ref,
            data_type="csv",
            message="\n".join(lines),
            metadata=metadata,
        )
