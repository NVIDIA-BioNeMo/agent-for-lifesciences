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

"""Lossless Context Management (LCM) Summary DAG primitives.

Adapted from Martian-Engineering/lossless-claw (MIT License, Ehrlich & Blackman
2026) and Mastra Observational Memory (Apache-2.0). Kept free of LangChain and
SQLAlchemy imports so both production assembly and GRPO training rollouts share
the same node representation, fanout rules, and prompt rendering.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import Any, Optional

from api.context.budget import estimate_tokens

# Minimum number of contiguous active sibling nodes at the same depth required
# before condensing them into a higher-depth parent node (lossless-claw default).
CONDENSED_MIN_FANOUT = 4

# Soft ceiling on total active summary-root tokens before sibling condensation
# is triggered (when at least CONDENSED_MIN_FANOUT siblings at the same depth exist).
SUMMARY_CONDENSE_TOKEN_THRESHOLD = 3_200

# Target token budgets per DAG node kind.
LEAF_TARGET_TOKENS = 900
AGGRESSIVE_LEAF_TARGET_TOKENS = 500
CONDENSED_TARGET_TOKENS = 1_200

# Maximum source tokens grouped into a single leaf summary node so the
# summarizer never has to digest an entire multi-turn trajectory in one call.
LEAF_CHUNK_MAX_TOKENS = 14_000

SUMMARY_HEADER = "[CONVERSATION SUMMARY through T{through}]"
SUMMARY_FOOTER = (
    "[End of summary. Turns up to T{through} are condensed in the LCM summary "
    "DAG above; exact measurements are in [SESSION LOG], and "
    'search_session_history(expand_id="sum_..." or scope="transcript") '
    "recovers full details.]"
)

_COLLAPSE_BLANK_LINES_RE = re.compile(r"(?:[ \t]*\r?\n){5,}")
_COLLAPSE_SPACE_RUN_RE = re.compile(r"[ \t]{32,}")


def sanitize_degenerate_whitespace(text: str) -> tuple[str, int]:
    """Collapse pathological whitespace/newline floods (e.g. 65k trailing ``\\n``).

    Preserves normal markdown paragraph breaks (up to 3 consecutive blank lines)
    and code indentation (<32 spaces) while stripping degenerate repetition runs
    that would otherwise blow out token estimates and trigger emergency compaction.

    Returns:
        Tuple of ``(sanitized_text, chars_removed)``.
    """
    if not text:
        return text, 0
    original_len = len(text)
    cleaned = _COLLAPSE_BLANK_LINES_RE.sub("\n\n\n\n", text)
    cleaned = _COLLAPSE_SPACE_RUN_RE.sub("    ", cleaned)
    # Trim trailing whitespace floods (>4 trailing newlines) cleanly.
    stripped_tail = cleaned.rstrip(" \t\r\n")
    if len(cleaned) - len(stripped_tail) > 4:
        cleaned = stripped_tail + "\n"
    return cleaned, max(0, original_len - len(cleaned))


def collapse_slice_refs(refs: list[str]) -> list[str]:
    """Deduplicate multi-record slice refs (``sdf_abc12345:1..40``) to base refs.

    Preserves first-seen order. When multiple slice indices of the same parent
    artifact appear, collapses them into ``<base_ref> (<N> slices)`` for display
    or ``<base_ref>`` for compact attribute lists.
    """
    base_order: list[str] = []
    slice_sets: dict[str, set[str]] = {}
    has_unsliced: set[str] = set()

    for raw in refs:
        if not raw:
            continue
        if ":" in raw:
            base, slice_key = raw.split(":", 1)
            if base not in slice_sets and base not in has_unsliced:
                base_order.append(base)
            slice_sets.setdefault(base, set()).add(slice_key)
        else:
            if raw not in slice_sets and raw not in has_unsliced:
                base_order.append(raw)
            has_unsliced.add(raw)

    collapsed: list[str] = []
    for base in base_order:
        slices = slice_sets.get(base, set())
        if len(slices) > 1 or base in has_unsliced:
            collapsed.append(base)
        elif len(slices) == 1:
            collapsed.append(f"{base}:{next(iter(slices))}")
        else:
            collapsed.append(base)
    return collapsed


def format_collapsed_refs_with_counts(refs: list[str]) -> list[str]:
    """Format artifact refs, annotating multi-slice bursts as ``base (N slices)``."""
    base_order: list[str] = []
    slice_sets: dict[str, set[str]] = {}
    has_unsliced: set[str] = set()

    for raw in refs:
        if not raw:
            continue
        if ":" in raw:
            base, slice_key = raw.split(":", 1)
            if base not in slice_sets and base not in has_unsliced:
                base_order.append(base)
            slice_sets.setdefault(base, set()).add(slice_key)
        else:
            if raw not in slice_sets and raw not in has_unsliced:
                base_order.append(raw)
            has_unsliced.add(raw)

    rendered: list[str] = []
    for base in base_order:
        slices = slice_sets.get(base, set())
        if len(slices) > 1:
            rendered.append(f"{base} ({len(slices)} slices)")
        elif len(slices) == 1 and base not in has_unsliced:
            rendered.append(f"{base}:{next(iter(slices))}")
        else:
            rendered.append(base)
    return rendered


def make_summary_id(
    conversation_id: Any,
    kind: str,
    min_turn_seq: int,
    max_turn_seq: int,
    content: str = "",
    salt: Optional[str] = None,
) -> str:
    """Mint an LCM summary node identifier ``sum_<16hex>``."""
    seed = "|".join(
        [
            str(conversation_id or "inmem"),
            kind,
            str(min_turn_seq),
            str(max_turn_seq),
            (content or "")[:256],
            salt if salt is not None else uuid.uuid4().hex,
        ]
    )
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return f"sum_{digest}"


def _xml_attr(value: str) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def render_summary_node_xml(node: dict[str, Any], max_refs_attr: int = 24) -> str:
    """Render a single LCM summary DAG node as an XML element."""
    node_id = _xml_attr(node.get("id") or "sum_unknown")
    kind = _xml_attr(node.get("kind") or "leaf")
    depth = int(node.get("depth") or 0)
    min_turn = int(node.get("min_turn_seq") or 1)
    max_turn = int(node.get("max_turn_seq") or min_turn)
    turns_label = f"T{min_turn}" if min_turn == max_turn else f"T{min_turn}..T{max_turn}"

    refs = collapse_slice_refs(list(node.get("artifact_refs") or []))
    refs_attr = ""
    if refs:
        shown = refs[:max_refs_attr]
        suffix = f",+{len(refs) - len(shown)}_more" if len(refs) > len(shown) else ""
        refs_attr = f' refs="{_xml_attr(",".join(shown) + suffix)}"'

    children = list(node.get("child_ids") or [])
    children_attr = ""
    if children:
        children_attr = f' parents_of="{_xml_attr(",".join(children[:12]))}"'

    body = (node.get("content") or "").strip()
    return (
        f'<summary id="{node_id}" kind="{kind}" depth="{depth}" '
        f'turns="{turns_label}"{refs_attr}{children_attr}>\n'
        f"{body}\n"
        f"</summary>"
    )


def render_active_dag(
    nodes: list[dict[str, Any]],
    through_turn_seq: Optional[int] = None,
) -> str:
    """Render ordered active LCM Summary DAG roots into the system summary block."""
    if not nodes:
        return ""
    ordered = sorted(
        nodes,
        key=lambda n: (
            int(n.get("min_turn_seq") or 0),
            int(n.get("max_turn_seq") or 0),
            -int(n.get("depth") or 0),
        ),
    )
    through = through_turn_seq or max(int(n.get("max_turn_seq") or 0) for n in ordered)
    rendered_nodes = "\n".join(render_summary_node_xml(n) for n in ordered)
    return "\n".join(
        [
            SUMMARY_HEADER.format(through=through),
            "<summaries>",
            rendered_nodes,
            "</summaries>",
            SUMMARY_FOOTER.format(through=through),
        ]
    )


def select_condensation_group(
    active_nodes: list[dict[str, Any]],
    *,
    min_fanout: int = CONDENSED_MIN_FANOUT,
    token_threshold: int = SUMMARY_CONDENSE_TOKEN_THRESHOLD,
    force: bool = False,
) -> Optional[tuple[int, list[dict[str, Any]]]]:
    """Find the shallowest contiguous run of ``>= min_fanout`` sibling nodes to condense.

    Mirrors ``lossless-claw``'s ``selectShallowestCondensationCandidate``:
    leaves stay untouched (append-only, prefix-cache friendly) until total
    active summary tokens exceed ``token_threshold`` (or ``force=True``) AND at
    least ``min_fanout`` contiguous same-depth nodes have accumulated.
    """
    if len(active_nodes) < min_fanout:
        return None

    total_tokens = sum(
        int(n.get("token_count") or estimate_tokens(n.get("content") or ""))
        for n in active_nodes
    )
    if not force and total_tokens <= token_threshold:
        return None

    ordered = sorted(
        active_nodes,
        key=lambda n: (int(n.get("min_turn_seq") or 0), int(n.get("max_turn_seq") or 0)),
    )
    depths = sorted({int(n.get("depth") or 0) for n in ordered})
    for target_depth in depths:
        run: list[dict[str, Any]] = []
        for node in ordered:
            if int(node.get("depth") or 0) == target_depth:
                run.append(node)
                if len(run) >= min_fanout:
                    # Condense up to min_fanout oldest siblings in one pass so
                    # newer siblings remain undisturbed.
                    return target_depth, run[:min_fanout]
            else:
                run = []
    return None
