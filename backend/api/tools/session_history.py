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

"""Lossless session recall across findings, artifacts, LCM summaries, and transcript.

Provides 4-store search (``findings``, ``artifacts``, ``summaries``,
``transcript``), paged lossless expansion via ``expand_id`` (``sum_*`` summary
DAG nodes, ``T1`` / ``T1..T3`` raw turn ranges, or ``text_*`` / artifact refs),
and bounded sub-query synthesis via ``question`` (Aevom port of LCM's
``lcm_expand_query``) without ever spawning nested ``text_*`` overflow blobs.
"""

from __future__ import annotations

from contextvars import ContextVar
import logging
import os
import re
from typing import Any, Optional

from api.context.budget import CHARS_PER_TOKEN
from api.state.format import is_envelope_text

from .base import (
    DEFAULT_MAX_RESPONSE_TOKENS,
    BaseTool,
    DataIOCategory,
    ToolResult,
    ToolType,
)

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 15
MAX_LIMIT = 50
DEFAULT_EXPAND_CHARS = 4_000
MAX_EXPAND_CHARS = 6_000
MAX_SUBQUERY_CONTEXT_CHARS = 84_000  # ~24,000 tokens
SUBQUERY_TIMEOUT_S = float(os.getenv("AEVOM_SUBQUERY_TIMEOUT_S", "45"))
SUBQUERY_BASE_MAX_TOKENS = 1_024
SUBQUERY_REASONING_MAX_TOKENS = 4_096
VALID_SCOPES = frozenset({"all", "findings", "artifacts", "summaries", "transcript"})

_TURN_SPEC_RE = re.compile(
    r"^[tT]?(\d+)(?:\s*(?:\.\.|-|:)\s*[tT]?(\d+))?$"
)
_in_subquery_ctx: ContextVar[bool] = ContextVar("lcm_in_subquery", default=False)

_SUBQUERY_SYSTEM_PROMPT = (
    "You are a lossless recall sub-agent inspecting raw session history. "
    "Answer the question concisely using ONLY exact facts, numbers, statistical "
    "metrics (Pearson r, Spearman rho, p-value, kcal/mol, pLDDT, ipTM), SMILES, "
    "compound names, and artifact IDs present in the provided session material. "
    "Keep internal reasoning minimal (<100 words); answer directly. "
    "Never invent or extrapolate numbers; if a requested detail is absent from "
    "this slice, state that explicitly."
)


def parse_turn_spec(spec: Optional[Any]) -> Optional[tuple[int, int]]:
    """Parse ``'1'``, ``'T2'``, ``'T1..T3'``, or ``'2-4'`` into ``(min_t, max_t)``."""
    if spec is None:
        return None
    if isinstance(spec, int):
        return (max(1, spec), max(1, spec))
    raw = str(spec).strip()
    if not raw:
        return None
    match = _TURN_SPEC_RE.match(raw)
    if not match:
        return None
    start = max(1, int(match.group(1)))
    end = max(start, int(match.group(2))) if match.group(2) else start
    return (start, end)


def _format_findings(findings: list[dict[str, Any]]) -> list[str]:
    lines = []
    for finding in findings:
        prefix = f"T{finding.get('turn_seq', 1)}.{finding.get('iteration', 0)}"
        summary = finding.get("summary") or finding.get("tool_name") or ""
        line = f"{prefix} {summary}".rstrip()
        if not finding.get("success", True):
            line += " [failed]"
        lines.append(line)
    return lines


def _format_artifacts(artifacts: list[dict[str, Any]]) -> list[str]:
    lines = []
    for artifact in artifacts:
        reference = artifact.get("reference", "unknown")
        data_type = artifact.get("data_type", "unknown")
        description = artifact.get("description") or ""
        line = f"{reference} ({data_type})"
        if description:
            line += f": {description}"
        lines.append(line)
    return lines


def _format_summaries(nodes: list[dict[str, Any]]) -> list[str]:
    lines = []
    for node in nodes:
        nid = node.get("id", "sum_unknown")
        depth = node.get("depth", 0)
        min_t = node.get("min_turn_seq", 1)
        max_t = node.get("max_turn_seq", min_t)
        span = f"T{min_t}" if min_t == max_t else f"T{min_t}..T{max_t}"
        status = "superseded" if node.get("superseded_by_id") else "active"
        snippet = " ".join((node.get("content") or "").split())
        if len(snippet) > 260:
            snippet = snippet[:257] + "..."
        lines.append(f"{nid} [{span}, d{depth}, {status}]: {snippet}")
    return lines


def _extract_snippet(text: str, query: Optional[str], width: int = 240) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= width:
        return compact
    if query:
        lower = compact.lower()
        idx = lower.find(query.lower())
        if idx < 0:
            for tok in query.lower().split():
                if len(tok) >= 3:
                    idx = lower.find(tok)
                    if idx >= 0:
                        break
        if idx >= 0:
            start = max(0, idx - width // 3)
            end = min(len(compact), start + width)
            prefix = "..." if start > 0 else ""
            suffix = "..." if end < len(compact) else ""
            return f"{prefix}{compact[start:end]}{suffix}"
    return compact[: width - 3] + "..."


def _format_transcript_hits(
    messages: list[dict[str, Any]], query: Optional[str]
) -> list[str]:
    lines = []
    for msg in messages:
        content = msg.get("content") or ""
        if is_envelope_text(content):
            continue
        t_seq = msg.get("turn_seq", 1)
        role = msg.get("role", "message")
        name = msg.get("name")
        role_tag = f"{role}:{name}" if name else role
        snippet = _extract_snippet(content, query)
        if snippet:
            lines.append(f"T{t_seq} [{role_tag}] ({len(content)} chars): {snippet}")
    return lines


def _render_raw_messages(messages: list[dict[str, Any]]) -> str:
    """Render raw turn messages losslessly (no per-message truncation).

    Callers bound output via ``offset_chars``/``max_chars`` paging or
    ``MAX_SUBQUERY_CONTEXT_CHARS`` so every character remains retrievable.
    """
    from api.context.lcm_dag import sanitize_degenerate_whitespace

    rendered: list[str] = []
    for msg in messages:
        content = msg.get("content") or ""
        if is_envelope_text(content):
            continue
        t_seq = msg.get("turn_seq", 1)
        role = msg.get("role", "message")
        name = msg.get("name")
        header = f"[T{t_seq} {role}:{name}]" if name else f"[T{t_seq} {role}]"
        tool_calls = msg.get("tool_calls") or []
        tc_part = ""
        if tool_calls:
            names = [
                tc.get("name") or (tc.get("function") or {}).get("name") or "tool"
                for tc in tool_calls
            ]
            tc_part = f" tool_calls={','.join(names)}"
        cleaned_body, _ = sanitize_degenerate_whitespace(content)
        body = cleaned_body.strip()
        rendered.append(f"{header}{tc_part}\n{body}".rstrip())
    return "\n\n".join(rendered)


def _resolve_subquery_client() -> Any:
    """Resolve the LLM client for ``question`` sub-queries.

    Prefers ``AEVOM_COMPACTION_MODEL_ID`` when configured, then the active
    conversation's model (via ``TurnRecorder.model_id``), falling back to the
    default ``api.llm.get_client()``. Preserves test doubles monkeypatched onto
    ``api.llm.get_client`` (which do not expose ``.config``).
    """
    from api.conversations import get_recorder
    from api.llm import create_client, get_client, get_model_config

    override = os.getenv("AEVOM_COMPACTION_MODEL_ID", "").strip()
    if override:
        try:
            return create_client(get_model_config(override))
        except Exception:
            logger.debug("Ignoring invalid AEVOM_COMPACTION_MODEL_ID=%s", override)

    client = get_client()
    cfg = getattr(client, "config", None)
    if cfg is not None:
        recorder = get_recorder()
        active_model_id = getattr(recorder, "model_id", None) if recorder is not None else None
        if active_model_id and active_model_id != getattr(cfg, "id", None):
            try:
                return create_client(get_model_config(active_model_id))
            except Exception:
                logger.debug(
                    "Falling back to default client for sub-query (model %s unavailable)",
                    active_model_id,
                )
    return client


def _subquery_token_budget(client: Any, attempt: int) -> int:
    """Compute completion token headroom, accounting for unconditional reasoning models."""
    cfg = getattr(client, "config", None)
    is_unconditional_reasoning = bool(
        cfg is not None
        and getattr(cfg, "supports_reasoning", False)
        and not getattr(cfg, "thinking_param", "")
        and getattr(cfg, "provider", "openai_compat") == "openai_compat"
    )
    base = SUBQUERY_REASONING_MAX_TOKENS if is_unconditional_reasoning else SUBQUERY_BASE_MAX_TOKENS
    requested = base if attempt == 0 else base * 2
    model_cap = getattr(cfg, "max_tokens", None)
    if isinstance(model_cap, int) and model_cap > 0:
        requested = min(requested, model_cap)
    return max(512, requested)


class SearchSessionHistoryTool(BaseTool):
    """Look up earlier results, artifacts, LCM summaries, and raw turns."""

    # Never wrap search_session_history output into nested text_* overflow blobs;
    # pagination is handled inline via offset_chars / max_chars.
    store_overflow_artifact: bool = False

    @property
    def name(self) -> str:
        return "search_session_history"

    @property
    def summary_template(self) -> str:
        return "Searching session history..."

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
                "name": "search_session_history",
                "description": (
                    "Search or losslessly expand session history: tool findings, "
                    "stored artifacts, `<summary id=\"sum_...\">` nodes, and raw "
                    "turns. Do NOT re-run docking, folds, or analyses to recover "
                    "an earlier result -- search or pass `expand_id` first.\n"
                    "Examples: `search_session_history(query=\"Pearson\")`, "
                    "`search_session_history(expand_id=\"sum_...\", question=\"exact r?\")`, "
                    "`search_session_history(expand_id=\"text_...\", offset_chars=0)`."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Free-text filter across findings, artifacts, summaries, and transcript.",
                        },
                        "tool": {
                            "type": "string",
                            "description": "Filter findings by tool name (e.g. 'vina_dock').",
                        },
                        "data_type": {
                            "type": "string",
                            "description": "Filter artifacts by type (e.g. 'pdb', 'sdf', 'csv', 'text').",
                        },
                        "scope": {
                            "type": "string",
                            "enum": ["all", "findings", "artifacts", "summaries", "transcript"],
                            "description": "Target store (default 'all').",
                        },
                        "turn_seq": {
                            "type": "string",
                            "description": "Turn or range filter, e.g. '1' or 'T1..T3'.",
                        },
                        "expand_id": {
                            "type": "string",
                            "description": "Page/inspect 'sum_...', 'T1..T2', or 'text_...'.",
                        },
                        "offset_chars": {
                            "type": "integer",
                            "description": "Start char offset for expand_id.",
                        },
                        "max_chars": {
                            "type": "integer",
                            "description": f"Page size for expand_id (max {MAX_EXPAND_CHARS}).",
                        },
                        "question": {
                            "type": "string",
                            "description": "Sub-query answered over expand_id.",
                        },
                        "limit": {
                            "type": "integer",
                            "description": f"Max matches per section (default {DEFAULT_LIMIT}, max {MAX_LIMIT}).",
                        },
                    },
                    "required": [],
                },
            },
        }

    def _safe_budget_chars(self) -> int:
        max_tokens = getattr(self, "max_response_tokens", DEFAULT_MAX_RESPONSE_TOKENS)
        return max(1_200, int(int(max_tokens) * CHARS_PER_TOKEN) - 240)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        expand_id = (arguments.get("expand_id") or "").strip() or None
        question = (arguments.get("question") or "").strip() or None
        query: Optional[str] = (arguments.get("query") or "").strip() or None
        tool_name: Optional[str] = (arguments.get("tool") or "").strip() or None
        data_type: Optional[str] = (arguments.get("data_type") or "").strip() or None
        if (
            not expand_id
            and question
            and arguments.get("turn_seq")
            and not query
            and not tool_name
            and not data_type
        ):
            expand_id = str(arguments["turn_seq"]).strip() or None

        if expand_id:
            return await self._execute_expand(expand_id, arguments, question)

        raw_scope = (arguments.get("scope") or "all").strip().lower()
        scope = raw_scope if raw_scope in VALID_SCOPES else "all"
        turn_range = parse_turn_spec(arguments.get("turn_seq"))

        try:
            limit = int(arguments.get("limit") or DEFAULT_LIMIT)
        except (TypeError, ValueError):
            limit = DEFAULT_LIMIT
        limit = max(1, min(limit, MAX_LIMIT))

        findings: list[dict[str, Any]] = []
        artifacts: list[dict[str, Any]] = []
        summaries: list[dict[str, Any]] = []
        transcript_hits: list[dict[str, Any]] = []

        if scope in ("all", "findings"):
            findings = await self._search_findings(
                query, tool_name, turn_range, limit
            )
        if scope in ("all", "artifacts") and turn_range is None:
            artifacts = await self._search_artifacts(
                query, data_type, limit, tool_name
            )
        # Only query summaries/transcript on 'all' when a query or turn filter
        # was given (unfiltered search_session_history() lists RESULTS+ARTIFACTS).
        if scope == "summaries" or (
            scope == "all" and (query is not None or turn_range is not None) and not tool_name and not data_type
        ):
            summaries = await self._search_summaries(query, turn_range, min(limit, 10))
        if scope == "transcript" or (
            scope == "all" and (query is not None or turn_range is not None) and not tool_name and not data_type
        ):
            transcript_hits = await self._search_transcript(
                query, turn_range, min(limit, 10)
            )

        if question and not _in_subquery_ctx.get() and (
            findings or artifacts or summaries or transcript_hits
        ):
            material = await self._build_search_subquery_material(
                findings=findings,
                artifacts=artifacts,
                summaries=summaries,
                transcript_hits=transcript_hits,
            )
            if material:
                target_label = query or tool_name or data_type or scope
                answer = await self._run_subquery(
                    target_label,
                    f"session search ({target_label})",
                    material,
                    question,
                )
                if answer:
                    return ToolResult.text(
                        f"Recall answer over session search (`{target_label}`):\n{answer}",
                        metadata={
                            "match_count": (
                                len(findings)
                                + len(artifacts)
                                + len(summaries)
                                + len(transcript_hits)
                            ),
                            "finding_count": len(findings),
                            "artifact_count": len(artifacts),
                            "summary_count": len(summaries),
                            "transcript_count": len(transcript_hits),
                            "subquery": True,
                            "source_chars": len(material),
                        },
                    )

        return self._render(
            query=query,
            tool_name=tool_name,
            data_type=data_type,
            scope=scope,
            turn_range=turn_range,
            findings=findings,
            artifacts=artifacts,
            summaries=summaries,
            transcript_hits=transcript_hits,
        )

    async def _build_search_subquery_material(
        self,
        *,
        findings: list[dict[str, Any]],
        artifacts: list[dict[str, Any]],
        summaries: list[dict[str, Any]],
        transcript_hits: list[dict[str, Any]],
    ) -> str:
        """Assemble lossless material across matched search stores for a sub-query."""
        parts: list[str] = []
        if findings:
            parts.append("RESULTS:\n" + "\n".join(_format_findings(findings)))
        if artifacts:
            parts.append("ARTIFACTS:\n" + "\n".join(_format_artifacts(artifacts)))
        if summaries:
            summary_blocks = [
                f"{n.get('id', 'sum')} (T{n.get('min_turn_seq', 1)}..T{n.get('max_turn_seq', 1)}, "
                f"d{n.get('depth', 0)}):\n{(n.get('content') or '').strip()}"
                for n in summaries
            ]
            parts.append("SUMMARIES:\n" + "\n\n".join(summary_blocks))
        if transcript_hits:
            rendered = _render_raw_messages(transcript_hits)
            if rendered:
                parts.append("MATCHING RAW TRANSCRIPT:\n" + rendered)
        elif findings or summaries:
            # Pull underlying raw messages for matched turns so exact values
            # beyond the finding/summary snippet are available to the sub-query.
            turn_seqs: list[int] = []
            for f in findings:
                ts = int(f.get("turn_seq") or 0)
                if ts > 0 and ts not in turn_seqs:
                    turn_seqs.append(ts)
            for n in summaries:
                for ts in range(int(n.get("min_turn_seq") or 1), int(n.get("max_turn_seq") or 1) + 1):
                    if ts not in turn_seqs:
                        turn_seqs.append(ts)
            raw_msgs: list[dict[str, Any]] = []
            for ts in sorted(turn_seqs)[:8]:
                raw_msgs.extend(await self._load_turn_messages(ts, ts))
            rendered = _render_raw_messages(raw_msgs)
            if rendered:
                parts.append("UNDERLYING RAW TRANSCRIPT:\n" + rendered)
        return "\n\n".join(parts)

    async def _execute_expand(
        self,
        expand_id: str,
        arguments: dict[str, Any],
        question: Optional[str],
    ) -> ToolResult:
        try:
            offset_chars = max(0, int(arguments.get("offset_chars") or 0))
        except (TypeError, ValueError):
            offset_chars = 0
        try:
            req_max = int(arguments.get("max_chars") or DEFAULT_EXPAND_CHARS)
        except (TypeError, ValueError):
            req_max = DEFAULT_EXPAND_CHARS
        page_chars = max(400, min(req_max, MAX_EXPAND_CHARS, self._safe_budget_chars() - 320))

        for_subquery = bool(question and not _in_subquery_ctx.get())
        full_text, label, meta = await self._resolve_expand_target(
            expand_id, for_subquery=for_subquery
        )
        if full_text is None:
            return ToolResult.text(
                f"Could not find `{expand_id}` in session summaries, turns, or stored artifacts.",
                metadata={"match_count": 0, "expand_id": expand_id},
            )

        if for_subquery and question:
            answer = await self._run_subquery(expand_id, label, full_text, question)
            if answer:
                return ToolResult.text(
                    f"Recall answer over {label} (`{expand_id}`):\n{answer}",
                    metadata={
                        **meta,
                        "expand_id": expand_id,
                        "subquery": True,
                        "source_chars": len(full_text),
                    },
                )

        total = len(full_text)
        start = min(offset_chars, total)
        end = min(total, start + page_chars)
        window = full_text[start:end]
        header = f"Expanded {label} (`{expand_id}`, chars {start}..{end} of {total}):"
        footer = ""
        if end < total:
            footer = (
                f"\n\n[More content available: call "
                f'search_session_history(expand_id="{expand_id}", '
                f"offset_chars={end}, max_chars={page_chars}) for next page]"
            )
        return ToolResult.text(
            f"{header}\n\n{window}{footer}",
            metadata={
                **meta,
                "expand_id": expand_id,
                "offset_chars": start,
                "end_chars": end,
                "total_chars": total,
                "has_more": end < total,
            },
        )

    async def _resolve_expand_target(
        self, expand_id: str, *, for_subquery: bool = False
    ) -> tuple[Optional[str], str, dict[str, Any]]:
        # 1. Summary DAG node: sum_<hex>
        if expand_id.startswith("sum_"):
            node, children, raw_msgs = await self._load_summary_expansion(
                expand_id, include_raw_messages=for_subquery
            )
            if node is None:
                return None, "", {}
            min_t = int(node.get("min_turn_seq") or 1)
            max_t = int(node.get("max_turn_seq") or min_t)
            span = f"T{min_t}" if min_t == max_t else f"T{min_t}..T{max_t}"
            parts = [
                f"Summary node {expand_id} (kind={node.get('kind')}, "
                f"depth={node.get('depth')}, turns={span}):\n{node.get('content', '').strip()}"
            ]
            if children:
                child_lines = [
                    f"- {c['id']} (T{c['min_turn_seq']}..T{c['max_turn_seq']}, d{c['depth']}):\n"
                    f"  {c.get('content', '').strip()}"
                    for c in children
                ]
                parts.append("Child summary nodes:\n" + "\n".join(child_lines))
            if for_subquery:
                span_findings = await self._search_findings(
                    None, None, (min_t, max_t), MAX_LIMIT
                )
                if span_findings:
                    parts.append(
                        f"Session findings ({span}):\n"
                        + "\n".join(_format_findings(span_findings))
                    )
            if raw_msgs:
                parts.append(
                    f"Underlying raw transcript ({span}):\n"
                    + _render_raw_messages(raw_msgs)
                )
            elif children:
                parts.append(
                    f'[To read raw messages directly, call search_session_history(expand_id="{span}")]'
                )
            return (
                "\n\n".join(parts),
                f"LCM summary {span}",
                {"match_count": 1, "min_turn_seq": min_t, "max_turn_seq": max_t},
            )

        # 2. Raw turn or turn range: T1, T1..T3, 2
        turn_range = parse_turn_spec(expand_id)
        if turn_range is not None:
            msgs = await self._load_turn_messages(turn_range[0], turn_range[1])
            span_findings = (
                await self._search_findings(None, None, turn_range, MAX_LIMIT)
                if for_subquery
                else []
            )
            if not msgs and not span_findings:
                return None, "", {}
            span = (
                f"T{turn_range[0]}"
                if turn_range[0] == turn_range[1]
                else f"T{turn_range[0]}..T{turn_range[1]}"
            )
            parts: list[str] = []
            if span_findings:
                parts.append(
                    f"Session findings ({span}):\n"
                    + "\n".join(_format_findings(span_findings))
                )
            if msgs:
                parts.append(_render_raw_messages(msgs))
            return (
                "\n\n".join(parts),
                f"transcript {span}",
                {
                    "match_count": len(msgs) or len(span_findings),
                    "min_turn_seq": turn_range[0],
                    "max_turn_seq": turn_range[1],
                },
            )

        # 3. Stored text / table / JSON artifact ref (e.g. text_*, csv_*, json_*)
        if self._storage is not None:
            try:
                payload = await self._storage.retrieve(expand_id)
                if payload is not None:
                    raw_bytes = (
                        payload
                        if isinstance(payload, (bytes, bytearray))
                        else getattr(payload, "content", None)
                    )
                    if isinstance(raw_bytes, (bytes, bytearray)):
                        text = raw_bytes.decode("utf-8", errors="replace")
                    else:
                        text = str(payload)
                    return text, f"artifact {expand_id}", {"match_count": 1}
            except Exception:
                logger.debug("Artifact retrieve failed for %s", expand_id, exc_info=True)

        return None, "", {}

    async def _run_subquery(
        self,
        expand_id: str,
        label: str,
        full_text: str,
        question: str,
    ) -> Optional[str]:
        """Run a bounded non-recursive sub-query (port of ``lcm_expand_query``)."""
        token = _in_subquery_ctx.set(True)
        try:
            import asyncio
            import inspect

            from api.context.compaction import (
                _call_client_complete,
                is_incomplete_finish_reason,
                strip_reasoning_leak,
            )

            client = _resolve_subquery_client()
            material = full_text[:MAX_SUBQUERY_CONTEXT_CHARS]
            base_user = (
                f"Session source: {label} ({expand_id})\n\n"
                f"<session_material>\n{material}\n</session_material>\n\n"
                f"Question: {question}"
            )

            for attempt in (0, 1):
                max_tokens = _subquery_token_budget(client, attempt)
                user_content = (
                    base_user
                    if attempt == 0
                    else (
                        base_user
                        + "\n\nAnswer directly in a few concise lines without lengthy thinking."
                    )
                )
                messages = [
                    {"role": "system", "content": _SUBQUERY_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ]

                async def _invoke(
                    _client: Any = client,
                    _messages: list[dict[str, str]] = messages,
                    _max_tokens: int = max_tokens,
                ) -> Any:
                    res = await asyncio.to_thread(
                        _call_client_complete, _client, _messages, _max_tokens
                    )
                    if inspect.isawaitable(res):
                        res = await res
                    return res

                response = await asyncio.wait_for(_invoke(), timeout=SUBQUERY_TIMEOUT_S)
                raw_content = getattr(response, "content", None) or ""
                finish_reason = getattr(response, "finish_reason", None)
                cleaned_raw, reasoning_only_leak = strip_reasoning_leak(raw_content)
                cleaned = cleaned_raw.strip()
                incomplete = is_incomplete_finish_reason(finish_reason)
                unclosed_think = reasoning_only_leak or (
                    "<think>" in raw_content.lower()
                    and "</think>" not in raw_content.lower()
                )
                if cleaned and not incomplete and not unclosed_think:
                    return cleaned
                logger.debug(
                    "Sub-query attempt %d incomplete/empty for %s "
                    "(finish_reason=%s, len=%d, max_tokens=%d)",
                    attempt + 1,
                    expand_id,
                    finish_reason,
                    len(cleaned),
                    max_tokens,
                )
            return None
        except asyncio.TimeoutError:
            logger.warning(
                "Sub-query timed out after %.1fs for %s; falling back to paged text",
                SUBQUERY_TIMEOUT_S,
                expand_id,
            )
            return None
        except Exception:
            logger.debug(
                "Sub-query LLM call unavailable for %s; falling back to paged text",
                expand_id,
                exc_info=True,
            )
            return None
        finally:
            _in_subquery_ctx.reset(token)

    async def _load_summary_expansion(
        self, summary_id: str, *, include_raw_messages: bool = False
    ) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        from api.conversations import get_recorder, get_summary_nodes_source

        recorder = get_recorder()
        if recorder is not None:
            try:
                node = await recorder.get_summary_node(summary_id)
                if node is None:
                    return None, [], []
                child_ids = list(node.get("child_ids") or [])
                children = (
                    await recorder.get_summary_children(child_ids)
                    if child_ids
                    else []
                )
                raw_msgs = (
                    await recorder.get_turns_messages(
                        int(node["min_turn_seq"]), int(node["max_turn_seq"])
                    )
                    if include_raw_messages or int(node.get("depth") or 0) == 0 or not children
                    else []
                )
                return node, children, raw_msgs
            except Exception:
                logger.warning("Summary expansion failed", exc_info=True)
                return None, [], []

        source = get_summary_nodes_source()
        if source is not None:
            all_nodes = {n.get("id"): n for n in source()}
            node = all_nodes.get(summary_id)
            if node is None:
                return None, [], []
            children = [
                all_nodes[cid]
                for cid in (node.get("child_ids") or [])
                if cid in all_nodes
            ]
            raw_msgs = (
                await self._load_turn_messages(
                    int(node.get("min_turn_seq") or 1),
                    int(node.get("max_turn_seq") or 1),
                )
                if include_raw_messages or int(node.get("depth") or 0) == 0 or not children
                else []
            )
            return node, children, raw_msgs
        return None, [], []

    async def _load_turn_messages(
        self, min_turn: int, max_turn: int
    ) -> list[dict[str, Any]]:
        from api.conversations import get_recorder, get_transcript_source

        recorder = get_recorder()
        if recorder is not None:
            try:
                return await recorder.get_turns_messages(min_turn, max_turn)
            except Exception:
                logger.warning("Turn message expansion failed", exc_info=True)
                return []

        source = get_transcript_source()
        if source is not None:
            return [
                m
                for m in source()
                if min_turn <= int(m.get("turn_seq") or 1) <= max_turn
            ]
        return []

    async def _search_findings(
        self,
        query: Optional[str],
        tool_name: Optional[str],
        turn_range: Optional[tuple[int, int]],
        limit: int,
    ) -> list[dict[str, Any]]:
        from api.conversations import (
            get_findings_source,
            get_recorder,
            search_findings_in_memory,
        )

        recorder = get_recorder()
        if recorder is not None:
            try:
                kwargs: dict[str, Any] = {
                    "query": query,
                    "tool_name": tool_name,
                    "limit": limit,
                }
                if turn_range is not None:
                    kwargs["turn_range"] = turn_range
                return await recorder.search_findings(**kwargs)
            except Exception:
                logger.warning("Findings search failed", exc_info=True)
                return []

        source = get_findings_source()
        if source is None:
            return []

        try:
            return search_findings_in_memory(
                source(),
                query=query,
                tool_name=tool_name,
                turn_range=turn_range,
                limit=limit,
            )
        except Exception:
            logger.warning("In-memory findings search failed", exc_info=True)
            return []

    async def _search_summaries(
        self,
        query: Optional[str],
        turn_range: Optional[tuple[int, int]],
        limit: int,
    ) -> list[dict[str, Any]]:
        from api.conversations import (
            get_recorder,
            get_summary_nodes_source,
            search_summaries_in_memory,
        )

        recorder = get_recorder()
        if recorder is not None:
            if not hasattr(recorder, "search_summaries"):
                return []
            try:
                return await recorder.search_summaries(
                    query=query, turn_range=turn_range, limit=limit
                )
            except Exception:
                logger.warning("Summary search failed", exc_info=True)
                return []

        source = get_summary_nodes_source()
        if source is None:
            return []
        try:
            return search_summaries_in_memory(
                source(), query=query, turn_range=turn_range, limit=limit
            )
        except Exception:
            logger.warning("In-memory summary search failed", exc_info=True)
            return []

    async def _search_transcript(
        self,
        query: Optional[str],
        turn_range: Optional[tuple[int, int]],
        limit: int,
    ) -> list[dict[str, Any]]:
        from api.conversations import (
            get_recorder,
            get_transcript_source,
            search_transcript_in_memory,
        )

        recorder = get_recorder()
        if recorder is not None:
            if not hasattr(recorder, "search_transcript_messages"):
                return []
            try:
                return await recorder.search_transcript_messages(
                    query=query, turn_range=turn_range, limit=limit
                )
            except Exception:
                logger.warning("Transcript search failed", exc_info=True)
                return []

        source = get_transcript_source()
        if source is None:
            return []
        try:
            return search_transcript_in_memory(
                source(), query=query, turn_range=turn_range, limit=limit
            )
        except Exception:
            logger.warning("In-memory transcript search failed", exc_info=True)
            return []

    async def _search_artifacts(
        self,
        query: Optional[str],
        data_type: Optional[str],
        limit: int,
        tool_name: Optional[str],
    ) -> list[dict[str, Any]]:
        if tool_name and not query and not data_type:
            return []

        storage = self._storage
        if storage is None or not hasattr(storage, "search_artifacts"):
            return []

        try:
            return await storage.search_artifacts(
                query=query, data_type=data_type, limit=limit
            )
        except Exception:
            logger.warning("Artifact search failed", exc_info=True)
            return []

    def _render(
        self,
        *,
        query: Optional[str],
        tool_name: Optional[str],
        data_type: Optional[str],
        scope: str,
        turn_range: Optional[tuple[int, int]],
        findings: list[dict[str, Any]],
        artifacts: list[dict[str, Any]],
        summaries: list[dict[str, Any]],
        transcript_hits: list[dict[str, Any]],
    ) -> ToolResult:
        turn_desc = ""
        if turn_range is not None:
            turn_desc = (
                f"turn=T{turn_range[0]}"
                if turn_range[0] == turn_range[1]
                else f"turn=T{turn_range[0]}..T{turn_range[1]}"
            )
        criteria = [
            part
            for part in (
                f'query="{query}"' if query else "",
                f"tool={tool_name}" if tool_name else "",
                f"data_type={data_type}" if data_type else "",
                f"scope={scope}" if scope != "all" else "",
                turn_desc,
            )
            if part
        ]
        described = ", ".join(criteria) if criteria else "everything"

        formatted_transcript = _format_transcript_hits(transcript_hits, query)
        total_matches = (
            len(findings)
            + len(artifacts)
            + len(summaries)
            + len(formatted_transcript)
        )

        if total_matches == 0:
            return ToolResult.text(
                f"No session history matches {described}. "
                f"Nothing has been computed or stored under those terms yet, "
                f"so this is work still to do rather than work to recover.",
                metadata={"match_count": 0},
            )

        sections = [f"Session history matching {described}:"]
        if findings:
            sections.append(
                "\n".join(["", "RESULTS", *_format_findings(findings)])
            )
        if artifacts:
            sections.append(
                "\n".join(["", "ARTIFACTS", *_format_artifacts(artifacts)])
            )
        if summaries:
            sections.append(
                "\n".join(["", "SUMMARIES", *_format_summaries(summaries)])
            )
        if formatted_transcript:
            sections.append(
                "\n".join(["", "TRANSCRIPT", *formatted_transcript])
            )

        rendered = "\n".join(sections)
        budget_chars = self._safe_budget_chars()
        if len(rendered) > budget_chars:
            rendered = (
                rendered[: budget_chars - 140].rstrip()
                + "\n... [search output bounded; narrow `query`, `scope`, `turn_seq`, or use `expand_id`]"
            )

        return ToolResult.text(
            rendered,
            metadata={
                "match_count": total_matches,
                "finding_count": len(findings),
                "artifact_count": len(artifacts),
                "summary_count": len(summaries),
                "transcript_count": len(formatted_transcript),
            },
        )
