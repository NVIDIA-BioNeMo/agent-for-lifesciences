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

"""Extract and render findings -- the facts a tool call produced.

The advantage this domain has over general-purpose agent memory is that its
results are not prose. A dock produces a number. A fold produces pLDDT and
ipTM. Both produce references into a store that already exists. Facts like
those can be recorded once and re-rendered verbatim forever, with no model
call, no hallucination, and no per-request cost -- which is why this system
leans on a ledger instead of summarization.

The rendered ``[SESSION LOG]`` block is what makes "re-dock that ligand to
recover the -9.5 we measured twenty iterations ago" unnecessary.
"""

from __future__ import annotations

from contextvars import ContextVar
import re
from typing import Any, Callable, Optional

from api.context.lcm_dag import collapse_slice_refs, format_collapsed_refs_with_counts
from api.references import REFERENCE_PATTERN as _REF_PATTERN
from api.state.format import format_session_log as _format_session_log

# Canonical scalar name -> the metadata keys tools actually populate.
# Several names exist for the same quantity because OpenFold3's API and the
# viewer metadata disagree; the ledger normalizes on one.
SCALAR_KEYS: dict[str, tuple[str, ...]] = {
    "affinity_kcal_mol": ("affinity_kcal_mol",),
    "top_affinity_kcal_mol": ("top_affinity_kcal_mol",),
    "n_compounds": ("n_compounds", "docked"),
    "conserved_waters": ("conserved_waters", "num_conserved_waters"),
    "plddt": ("plddt_score", "complex_plddt_score"),
    "iptm": ("iptm_score",),
    "ptm": ("ptm_score",),
    "confidence": ("confidence_score",),
    "molecular_weight": ("molecular_weight",),
    "logp": ("logp",),
    "tpsa": ("tpsa",),
    "loo_roc_auc": ("loo_roc_auc",),
    "num_actives": ("num_actives",),
    "pearson_r": ("pearson_r",),
    "spearman_rho": ("spearman_rho", "spearman_r"),
    "p_value": ("p_value",),
    "r2": ("r2", "r_squared"),
    "rmse": ("rmse",),
    "mae": ("mae",),
}

# How each scalar reads in the session log. Units matter: "-9.5" alone
# invites the model to compare it against a pLDDT.
_SCALAR_RENDERERS: dict[str, str] = {
    "affinity_kcal_mol": "{:.2f} kcal/mol",
    "top_affinity_kcal_mol": "best {:.2f} kcal/mol",
    "n_compounds": "{:.0f} compounds",
    "conserved_waters": "{:.0f} conserved waters",
    "plddt": "pLDDT {:.1f}",
    "iptm": "ipTM {:.3f}",
    "ptm": "pTM {:.3f}",
    "confidence": "confidence {:.3f}",
    "molecular_weight": "MW {:.1f}",
    "logp": "LogP {:.2f}",
    "tpsa": "TPSA {:.1f}",
    "loo_roc_auc": "LOO AUC {:.3f}",
    "num_actives": "{:.0f} actives",
    "pearson_r": "Pearson r={:.4f}",
    "spearman_rho": "Spearman rho={:.4f}",
    "p_value": "p={:.4g}",
    "r2": "R2={:.4f}",
    "rmse": "RMSE {:.3f}",
    "mae": "MAE {:.3f}",
}

_STAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pearson_r",
        re.compile(r"\bpearson(?:\s+r|\s+corr(?:elation)?)?\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", re.IGNORECASE),
    ),
    (
        "spearman_rho",
        re.compile(r"\bspearman(?:\s+(?:rho|r|corr(?:elation)?))?\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", re.IGNORECASE),
    ),
    (
        "r2",
        re.compile(r"\bR(?:\^2|2|_squared)\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", re.IGNORECASE),
    ),
    (
        "rmse",
        re.compile(r"\bRMSE\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", re.IGNORECASE),
    ),
    (
        "mae",
        re.compile(r"\bMAE\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", re.IGNORECASE),
    ),
)
_P_VALUE_RE = re.compile(
    r"\bp(?:-value|_value)?\s*[:=]\s*([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)
_SAMPLE_N_RE = re.compile(r"\bn\s*=\s*(\d+)\b", re.IGNORECASE)

# Arguments long enough to be data rather than a handle. A SMILES string or a
# block of Python in the log would drown the facts it exists to surface.
_MAX_ARG_CHARS = 40

# What a stored argument is allowed to cost. Generous next to the rendered
# line, because retrieval searches this column, but bounded -- a session's
# worth of python_execute source would otherwise dominate the table.
_MAX_STORED_ARG_CHARS = 500


def _find_refs(value: Any) -> list[str]:
    """Return artifact references appearing anywhere in a value."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [ref for item in value for ref in _find_refs(item)]
    if isinstance(value, dict):
        return [ref for item in value.values() for ref in _find_refs(item)]
    return _REF_PATTERN.findall(str(value))


def _extract_scalars(metadata: dict[str, Any]) -> dict[str, float]:
    """Pull known numeric results out of a tool's metadata."""
    scalars: dict[str, float] = {}
    for canonical, source_keys in SCALAR_KEYS.items():
        for key in source_keys:
            value = metadata.get(key)
            if value is None:
                continue
            try:
                scalars[canonical] = float(value)
            except (TypeError, ValueError):
                continue
            break
    return scalars


def _render_scalars(scalars: dict[str, Any]) -> str:
    """Render scalars the way a chemist would read them back."""
    parts = []
    for name, value in scalars.items():
        template = _SCALAR_RENDERERS.get(name)
        if template is None:
            parts.append(f"{name} {value}")
            continue
        try:
            parts.append(template.format(float(value)))
        except (TypeError, ValueError):
            parts.append(f"{name} {value}")
    return ", ".join(parts)


def _render_arguments(arguments: dict[str, Any]) -> str:
    """Render a call's arguments compactly, keeping handles and dropping data."""
    parts = []
    for key, value in arguments.items():
        if value is None:
            continue
        text = str(value)
        if len(text) > _MAX_ARG_CHARS:
            continue
        parts.append(f"{key}={text}")
    return ", ".join(parts)


def _truncate_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Bound what a single call's arguments cost to keep."""
    bounded: dict[str, Any] = {}
    for key, value in arguments.items():
        if isinstance(value, str) and len(value) > _MAX_STORED_ARG_CHARS:
            bounded[key] = value[:_MAX_STORED_ARG_CHARS] + "...[truncated]"
        else:
            bounded[key] = value
    return bounded


def _extract_stats_from_segment(segment: str) -> dict[str, float]:
    """Extract statistical scalars from one text block or table row."""
    found: dict[str, float] = {}
    for canonical, pattern in _STAT_PATTERNS:
        for match in pattern.finditer(segment):
            try:
                val = float(match.group(1))
            except (TypeError, ValueError):
                continue
            if canonical in ("pearson_r", "spearman_rho") and not (-1.0 <= val <= 1.0):
                continue
            if canonical == "r2" and val > 1.0:
                continue
            if canonical in ("rmse", "mae") and val < 0.0:
                continue
            found[canonical] = val
            break
    if found:
        for p_match in _P_VALUE_RE.finditer(segment):
            try:
                p_val = float(p_match.group(1))
            except (TypeError, ValueError):
                continue
            if 0.0 <= p_val <= 1.0:
                found["p_value"] = p_val
                break
        n_match = _SAMPLE_N_RE.search(segment)
        if n_match:
            try:
                found["n_compounds"] = float(int(n_match.group(1)))
            except (TypeError, ValueError):
                pass
    return found


def _extract_text_statistics(tool_name: str, text: str) -> dict[str, float]:
    """Extract unambiguous SAR/statistical scalars printed by ``python_execute``.

    When stdout reports multiple conditions (e.g. comparing several receptor
    water combinations in one table), parse line-by-line so ``r`` and ``p``
    stay paired from the same row and select the strongest correlation row
    rather than arbitrarily keeping only the first line.
    """
    if tool_name != "python_execute" or not text:
        return {}

    per_line = [
        stats
        for line in text.splitlines()
        if (stats := _extract_stats_from_segment(line))
    ]
    if len(per_line) > 1:
        def _rank(row: dict[str, float]) -> tuple[int, float, float]:
            if "pearson_r" in row:
                return (3, abs(row["pearson_r"]), -row.get("p_value", 1.0))
            if "spearman_rho" in row:
                return (2, abs(row["spearman_rho"]), -row.get("p_value", 1.0))
            if "r2" in row:
                return (1, row["r2"], -row.get("p_value", 1.0))
            return (0, 0.0, 0.0)

        best = max(per_line, key=_rank)
        # Preserve a shared n=... printed in a header line if the winning row omitted it.
        if "n_compounds" not in best:
            n_match = _SAMPLE_N_RE.search(text)
            if n_match:
                try:
                    best = {**best, "n_compounds": float(int(n_match.group(1)))}
                except (TypeError, ValueError):
                    pass
        return best

    return _extract_stats_from_segment(text)


def build_summary(
    tool_name: str,
    arguments: dict[str, Any],
    scalars: dict[str, Any],
    output_refs: list[str],
    success: bool,
    fallback: str = "",
) -> str:
    """Render one finding as a single session-log line.

    Args:
        tool_name: Tool that ran.
        arguments: What it was called with.
        scalars: Numeric results extracted from its metadata.
        output_refs: Artifacts it produced.
        success: Whether it succeeded.
        fallback: Text to use when there are no scalars, e.g. the head of the
            tool's own response.

    Returns:
        A line like ``vina_dock(lig=sdf_a1b2c3d4) -> -9.50 kcal/mol [pdb_c3]``.
    """
    line = f"{tool_name}({_render_arguments(arguments)})"

    if not success:
        return f"{line} -> failed: {fallback[:120]}" if fallback else f"{line} -> failed"

    if scalars:
        line += f" -> {_render_scalars(scalars)}"
    elif fallback:
        line += f" -> {fallback[:120]}"

    if output_refs:
        # Avoid re-collapsing strings already annotated by format_collapsed_refs_with_counts.
        already_formatted = any(" (" in ref for ref in output_refs)
        collapsed_all = (
            list(output_refs)
            if already_formatted
            else format_collapsed_refs_with_counts(output_refs)
        )
        compact_refs = collapsed_all[:10]
        if len(collapsed_all) > 10:
            compact_refs.append(f"+{len(collapsed_all) - 10} more")
        line += f" [{', '.join(compact_refs)}]"
    return line


def extract_finding(
    tool_name: str,
    arguments: dict[str, Any],
    result: Any,
) -> dict[str, Any]:
    """Turn a tool execution into a ledger row."""
    from api.tools.base import ContentType

    metadata = getattr(result, "metadata", None) or {}
    content_type = getattr(result, "content_type", None)
    success = content_type is not ContentType.ERROR

    input_refs = sorted(set(collapse_slice_refs(_find_refs(arguments))))

    try:
        rendered = result.to_tool_response()
    except Exception:
        rendered = str(getattr(result, "data", ""))

    raw_output_refs: list[str] = []
    if content_type is ContentType.DATA_REFERENCE and isinstance(result.data, str):
        raw_output_refs.append(result.data)
    # Structured metadata refs (e.g. dock_library poses_ref/scores_ref, skill outputs).
    for meta_key in ("poses_ref", "scores_ref", "outputs"):
        raw_output_refs.extend(_find_refs(metadata.get(meta_key)))
    # python_execute announces the artifacts it created in its own output and
    # nowhere else, and it is the main way refs come into existence.
    if success:
        raw_output_refs.extend(_find_refs(rendered))

    input_base_set = {r.split(":", 1)[0] for r in input_refs}
    filtered_raw = [
        ref
        for ref in raw_output_refs
        if ref not in input_refs and ref.split(":", 1)[0] not in input_base_set
    ]

    # When a tool (e.g. dock_library) stores a full multi-record artifact as
    # metadata["poses_ref"] alongside its true n_compounds count, its prose
    # table only prints a capped top-N preview (e.g. 40 of 150 poses).
    # Collapse those preview slice refs to the base ref so the summary does not
    # mislabel a 150-pose SDF as "(40 slices)".
    full_set_bases: set[str] = set()
    poses_ref = metadata.get("poses_ref")
    if isinstance(poses_ref, str) and poses_ref.strip():
        full_set_bases.add(poses_ref.strip().split(":", 1)[0])
    display_input = [
        ref.split(":", 1)[0] if ref.split(":", 1)[0] in full_set_bases else ref
        for ref in filtered_raw
    ]
    display_refs = format_collapsed_refs_with_counts(display_input)
    output_refs = sorted(set(collapse_slice_refs(filtered_raw)))

    scalars = _extract_scalars(metadata)
    if success and not scalars:
        scalars = _extract_text_statistics(tool_name, rendered)

    fallback = "" if scalars else " ".join(rendered.split())

    return {
        "arguments": _truncate_arguments(arguments),
        "input_refs": input_refs,
        "output_refs": output_refs,
        "scalars": scalars,
        "summary": build_summary(
            tool_name, arguments, scalars, display_refs, success, fallback
        ),
        "success": success,
    }


# Re-exported so callers reading the ledger can render it without reaching
# across packages. The implementation lives beside the other prompt-envelope
# formatters, which the training agent imports from a venv with no DB driver.
format_session_log = _format_session_log


# -- Searching a ledger held in memory --------------------------------------
#
# Production keeps findings in PostgreSQL and searches them there. Training
# rollouts keep them on an in-process SessionState with no database behind it.
# Both have to answer the same question, or search_session_history would exist
# only in deployment and the trained policy would never learn to reach for it.

_findings_source_ctx: ContextVar[Optional[Callable[[], list[dict[str, Any]]]]] = (
    ContextVar("findings_source", default=None)
)


def set_findings_source(source: Optional[Callable[[], list[dict[str, Any]]]]) -> Any:
    """Provide an in-memory ledger for this request. Returns a reset token."""
    return _findings_source_ctx.set(source)


def reset_findings_source(token: Any) -> None:
    """Withdraw the in-memory ledger."""
    _findings_source_ctx.reset(token)


def get_findings_source() -> Optional[Callable[[], list[dict[str, Any]]]]:
    """Return this request's in-memory ledger accessor, if one was provided."""
    return _findings_source_ctx.get()


def search_findings_in_memory(
    findings: list[dict[str, Any]],
    query: Optional[str] = None,
    tool_name: Optional[str] = None,
    turn_range: Optional[tuple[int, int]] = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Filter a ledger by tool, turn range, and substring, newest first."""
    rows = list(findings)
    if tool_name:
        rows = [row for row in rows if row.get("tool_name") == tool_name]
    if turn_range is not None:
        rows = [
            row
            for row in rows
            if turn_range[0] <= int(row.get("turn_seq") or 1) <= turn_range[1]
        ]

    if query:
        needle = query.lower()
        tokens = [tok for tok in needle.split() if len(tok) >= 2]
        rows = [
            row
            for row in rows
            if needle in (row.get("summary") or "").lower()
            or needle in (row.get("tool_name") or "").lower()
            or (
                len(tokens) > 1
                and all(
                    tok in (row.get("summary") or "").lower()
                    or tok in (row.get("tool_name") or "").lower()
                    for tok in tokens
                )
            )
        ]

    return list(reversed(rows))[:limit]


# -- In-memory transcript & summary sources (training parity & offline tests) --

_transcript_source_ctx: ContextVar[
    Optional[Callable[[], list[dict[str, Any]]]]
] = ContextVar("transcript_source", default=None)

_summary_nodes_source_ctx: ContextVar[
    Optional[Callable[[], list[dict[str, Any]]]]
] = ContextVar("summary_nodes_source", default=None)


def set_transcript_source(
    source: Optional[Callable[[], list[dict[str, Any]]]]
) -> Any:
    """Provide an in-memory transcript message list accessor."""
    return _transcript_source_ctx.set(source)


def reset_transcript_source(token: Any) -> None:
    """Withdraw the in-memory transcript accessor."""
    _transcript_source_ctx.reset(token)


def get_transcript_source() -> Optional[Callable[[], list[dict[str, Any]]]]:
    """Return this request's in-memory transcript accessor, if set."""
    return _transcript_source_ctx.get()


def set_summary_nodes_source(
    source: Optional[Callable[[], list[dict[str, Any]]]]
) -> Any:
    """Provide an in-memory LCM summary node list accessor."""
    return _summary_nodes_source_ctx.set(source)


def reset_summary_nodes_source(token: Any) -> None:
    """Withdraw the in-memory summary node accessor."""
    _summary_nodes_source_ctx.reset(token)


def get_summary_nodes_source() -> Optional[Callable[[], list[dict[str, Any]]]]:
    """Return this request's in-memory summary node accessor, if set."""
    return _summary_nodes_source_ctx.get()


def search_summaries_in_memory(
    nodes: list[dict[str, Any]],
    query: Optional[str] = None,
    turn_range: Optional[tuple[int, int]] = None,
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Filter in-memory LCM summary nodes by turn range and query."""
    rows = list(nodes)
    if turn_range is not None:
        rows = [
            n
            for n in rows
            if int(n.get("max_turn_seq") or 1) >= turn_range[0]
            and int(n.get("min_turn_seq") or 1) <= turn_range[1]
        ]
    if query:
        needle = query.lower()
        tokens = [tok for tok in needle.split() if len(tok) >= 2]
        rows = [
            n
            for n in rows
            if needle in (n.get("content") or "").lower()
            or (
                len(tokens) > 1
                and all(tok in (n.get("content") or "").lower() for tok in tokens)
            )
        ]
    return list(reversed(rows))[:limit]


def search_transcript_in_memory(
    messages: list[dict[str, Any]],
    query: Optional[str] = None,
    turn_range: Optional[tuple[int, int]] = None,
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Filter in-memory transcript messages by turn range and query."""
    rows = list(messages)
    if turn_range is not None:
        rows = [
            m
            for m in rows
            if turn_range[0] <= int(m.get("turn_seq") or 1) <= turn_range[1]
        ]
    if query:
        needle = query.lower()
        tokens = [tok for tok in needle.split() if len(tok) >= 2]
        rows = [
            m
            for m in rows
            if needle in (m.get("content") or "").lower()
            or needle in (m.get("name") or "").lower()
            or (
                len(tokens) > 1
                and all(tok in (m.get("content") or "").lower() for tok in tokens)
            )
        ]
    return list(reversed(rows))[:limit]
