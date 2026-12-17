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

"""Shared formatters for state injected into the LLM system prompt.

Used by both the production LangGraph state modifier
(``backend/api/graph/state_modifier.py``) and the training-side
``AevomSimpleAgent`` (``training/agents/aevom_simple_agent/app.py``)
so that the LLM sees identical state envelopes in both regimes.

The formatters operate on plain ``dict`` / ``list`` inputs so they can
be called from any process (training does not have access to the
LangGraph ``AevomState`` typed dict).
"""

from __future__ import annotations

from typing import Any, Optional

# Cap mirrors production: bounded prompt growth even on long episodes.
MAX_STORAGE_ARTIFACTS_IN_PROMPT = 20
MAX_SELECTIONS_IN_PROMPT = 5
MAX_DESCRIPTION_LEN = 50

# The session log is one line per tool call, so it is small by construction.
# The cap only guards a pathological episode.
MAX_FINDINGS_IN_PROMPT = 40

# The candidate block exists to stop the agent submitting a worse molecule than
# one it already found, which a short list does as well as a long one. Anything
# beyond this is query_candidates' job.
MAX_CANDIDATES_IN_PROMPT = 8
MAX_CANDIDATE_SMILES_LEN = 60

# Exclusions are ordered by how many candidates each accounts for, so a short
# list holds the ones actually costing enumerations.
MAX_EXCLUSIONS_IN_PROMPT = 6

# Marks where the injected envelope begins. The training agent strips from
# here before re-injecting, so an envelope that did not start with this would
# stack a stale copy on every turn. Exported rather than duplicated for that
# reason: whichever block comes first, both sides must agree on it.
INJECTION_SENTINEL = "\n\n[VIEWER STATE:"

# The envelope now travels as its own message, last in the prompt, rather than
# appended to the system prompt. It changes after almost every tool call, and
# anywhere earlier it invalidated the provider's prefix cache for everything
# after it -- the whole conversation, on every iteration. A message whose text
# begins with this prefix is an envelope; both production and training find,
# replace and place it by that test.
ENVELOPE_PREFIX = INJECTION_SENTINEL.lstrip()

# Closes the standalone envelope. It arrives in a user-role slot on most
# providers, so it says what it is: the model must not answer it as if the
# user had written it.
ENVELOPE_FOOTER = (
    "[The session state above is refreshed automatically before each of your "
    "steps. It is not a message from the user.]"
)


def is_envelope_text(text: Any) -> bool:
    """Whether a message's text is a state envelope."""
    return isinstance(text, str) and text.lstrip().startswith(ENVELOPE_PREFIX)


def format_viewer_state(viewer_state: dict) -> str:
    structures = viewer_state.get("structures", [])
    if not structures:
        return "[VIEWER STATE: Empty - no structures loaded]"

    parts = []
    for struct in structures:
        label = struct.get("label", "unknown")
        stype = struct.get("structure_type", "unknown")
        chains = struct.get("chain_ids", [])
        residues = struct.get("residue_count", 0)
        atoms = struct.get("atom_count", 0)
        pdb_ref = struct.get("pdb_ref", "")

        flags = []
        if struct.get("has_polymer"):
            flags.append("polymer")
        if struct.get("has_ligand"):
            flags.append("ligand")
        if struct.get("has_water"):
            flags.append("water")

        ref_part = f" ref={pdb_ref}" if pdb_ref else ""
        part = (
            f"{label} ({stype}{ref_part}): {len(chains)} chains, "
            f"{residues} residues, {atoms} atoms"
        )
        if flags:
            part += f" [{', '.join(flags)}]"
        parts.append(part)

    selection_info = ""
    if viewer_state.get("has_selection"):
        sel_info = viewer_state.get("selection_info", "")
        selection_info = f" | Selection: {sel_info}"

    return f"[VIEWER STATE: {'; '.join(parts)}{selection_info}]"


def _records_note(reference: str, metadata: dict) -> str:
    """How to reach one molecule of a multi-record SDF.

    Outside the description's truncation: a model that cannot see the record
    syntax treats a library as one molecule.
    """
    try:
        count = int(metadata.get("num_records") or 0)
    except (TypeError, ValueError):
        return ""
    if count <= 1:
        return ""
    table = f", table {metadata['manifest_ref']}" if metadata.get("manifest_ref") else ""
    return f" [{count} records, one is {reference}:N{table}]"


# High-salience tool names and scalar keys used to pin milestone rows per
# evicted turn when a burst of loop calls overflows MAX_FINDINGS_IN_PROMPT.
_MILESTONE_TOOLS = frozenset(
    {
        "crystal_waters",
        "prepare_receptor",
        "dock_library",
        "vina_dock",
        "boltz2",
        "openfold3",
        "pharmacophore_model",
        "pharmacophore_screen",
        "molecule_gates",
        "admet_predict",
        "pdb_fetch",
    }
)
_STATISTICAL_SCALAR_KEYS = frozenset(
    {"pearson_r", "spearman_rho", "p_value", "r2", "rmse", "mae"}
)
_SAMPLE_BURST_TYPES = frozenset({"mmcif", "text"})


def _is_foundational_artifact(artifact: dict) -> bool:
    """Return True for tables, multi-record libraries, and input/receptor structures."""
    dtype = str(artifact.get("data_type") or "").lower()
    meta = artifact.get("metadata") or {}
    if dtype in ("csv", "tsv", "parquet"):
        return True
    if dtype in ("sdf", "smiles"):
        try:
            count = int(meta.get("num_records") or 0)
        except (TypeError, ValueError):
            count = 0
        if count > 1 or meta.get("records"):
            return True
    if dtype == "pdb":
        source = str(meta.get("source") or "").lower()
        desc = str(artifact.get("description") or "").lower()
        if (
            meta.get("uploaded")
            or source in ("pdb_fetch", "prepare_receptor", "crystal_waters", "upload")
            or "receptor" in desc
            or "uploaded" in desc
            or "prepared" in desc
        ):
            return True
    return False


def _render_storage_item(artifact: dict, max_description_len: int) -> str:
    ref = artifact.get("reference", "unknown")
    dtype = artifact.get("data_type", "unknown")
    desc = artifact.get("description") or ""
    if desc and len(desc) > max_description_len:
        desc = desc[: max_description_len - 3] + "..."
    return f"{ref} ({dtype}): {desc}{_records_note(ref, artifact.get('metadata') or {})}"


def format_storage_state(
    storage_state: dict,
    *,
    max_artifacts: int = MAX_STORAGE_ARTIFACTS_IN_PROMPT,
    max_description_len: int = MAX_DESCRIPTION_LEN,
    available_tools: Optional[set[str]] = None,
) -> str:
    artifacts = storage_state.get("artifacts", [])
    if not artifacts:
        return "[STORAGE STATE: Empty - no artifacts stored]"

    if len(artifacts) <= max_artifacts:
        parts = [_render_storage_item(a, max_description_len) for a in artifacts]
        return f"[STORAGE STATE: {'; '.join(parts)}]"

    # Collapse homogeneous bursts (>8 items) of ephemeral sample types (mmcif, text)
    # while keeping their 2 newest representatives inline so 100+ pose samples never
    # crowd out tables or receptor structures.
    burst_indices: dict[str, list[int]] = {}
    for idx, art in enumerate(artifacts):
        dtype = str(art.get("data_type") or "").lower()
        if dtype in _SAMPLE_BURST_TYPES:
            burst_indices.setdefault(dtype, []).append(idx)

    collapsed_indices: set[int] = set()
    burst_notes: list[str] = []
    for dtype, idxs in burst_indices.items():
        if len(idxs) > 8:
            to_collapse = idxs[2:]
            collapsed_indices.update(to_collapse)
            burst_notes.append(
                f"(+{len(to_collapse)} earlier {dtype} artifacts via "
                f"search_session_history(data_type='{dtype}'))"
            )

    candidates = [
        (idx, art)
        for idx, art in enumerate(artifacts)
        if idx not in collapsed_indices
    ]

    slot_budget = max(1, max_artifacts - len(burst_notes))
    if len(candidates) <= slot_budget:
        selected = [art for _, art in candidates]
    else:
        pin_cap = min(8, max(2, slot_budget // 3))
        recent_cap = max(1, slot_budget - pin_cap)
        recent_slice = candidates[:recent_cap]
        recent_refs = {art.get("reference") for _, art in recent_slice}

        # Scan oldest-first (artifacts arrive newest-first) so Turn-1 uploaded
        # receptors, datasets, and multi-record libraries are pinned even when
        # many intermediate CSV/SDF tables accumulate in later turns.
        pinned: list[dict] = []
        for _, art in reversed(candidates[recent_cap:]):
            if len(pinned) >= pin_cap:
                break
            if art.get("reference") not in recent_refs and _is_foundational_artifact(art):
                pinned.append(art)

        remaining_slots = slot_budget - len(recent_slice) - len(pinned)
        used_refs = recent_refs | {a.get("reference") for a in pinned}
        extras: list[dict] = []
        if remaining_slots > 0:
            for _, art in candidates[recent_cap:]:
                if len(extras) >= remaining_slots:
                    break
                if art.get("reference") not in used_refs:
                    extras.append(art)

        selected = [art for _, art in recent_slice] + extras + pinned

    parts = [_render_storage_item(a, max_description_len) for a in selected]
    parts.extend(burst_notes)

    # Naming the tool matters. "and N more" on its own is a dead end: the
    # model can see that something is missing but has no way to reach it, so
    # it re-runs work it already did. Collapsed burst items are already
    # accounted for in ``burst_notes``, so count only remaining unshown items.
    hidden = len(candidates) - len(selected)
    suffix = ""
    if hidden > 0:
        can_search = (
            available_tools is None or "search_session_history" in available_tools
        )
        if can_search:
            suffix = (
                f"; ... and {hidden} more not shown "
                f"- use search_session_history to find them"
            )
        else:
            suffix = f"; ... and {hidden} more not shown"

    return f"[STORAGE STATE: {'; '.join(parts)}{suffix}]"


def _finding_salience(finding: dict) -> tuple[int, int]:
    """Score a finding for per-turn milestone pinning when the session log overflows."""
    score = 0
    if finding.get("success", True):
        score += 2
    scalars = finding.get("scalars") or {}
    if isinstance(scalars, dict) and scalars:
        score += 3
        if any(k in _STATISTICAL_SCALAR_KEYS for k in scalars):
            score += 5
    summary = str(finding.get("summary") or "")
    tool_name = str(finding.get("tool_name") or summary.split("(", 1)[0]).strip()
    if tool_name in _MILESTONE_TOOLS:
        score += 4
    elif any(lbl in summary for lbl in ("Pearson r=", "Spearman rho=", "RMSE ", "R2=")):
        score += 5
    if finding.get("output_refs") or "[" in summary:
        score += 1
    return (score, int(finding.get("iteration") or 0))


def _select_stratified_findings(
    findings: list[dict], max_entries: int
) -> tuple[list[dict], list[dict]]:
    """Partition findings into ``(pinned_earlier_milestones, recent_tail)``."""
    milestone_cap = min(12, max_entries // 3)
    tentative_recent_count = max(1, max_entries - milestone_cap)
    evicted = findings[:-tentative_recent_count]
    if not evicted:
        return [], findings[-max_entries:]

    by_turn: dict[int, list[tuple[int, dict]]] = {}
    for idx, f in enumerate(evicted):
        t_seq = int(f.get("turn_seq") or 1)
        by_turn.setdefault(t_seq, []).append((idx, f))

    # Pick up to 2 highest-salience milestones from each evicted turn.
    per_turn_picks: list[tuple[int, int, dict]] = []
    for t_seq in sorted(by_turn):
        ranked = sorted(
            by_turn[t_seq],
            key=lambda pair: _finding_salience(pair[1]),
            reverse=True,
        )
        for orig_idx, item in ranked[:2]:
            salience, _ = _finding_salience(item)
            per_turn_picks.append((salience, orig_idx, item))

    if len(per_turn_picks) > milestone_cap:
        # Ensure at least 1 top milestone per earliest turns, then rank by salience.
        seen_turns: set[int] = set()
        first_pass: list[tuple[int, int, dict]] = []
        rest_pass: list[tuple[int, int, dict]] = []
        for entry in sorted(per_turn_picks, key=lambda x: (-x[0], x[1])):
            t_seq = int(entry[2].get("turn_seq") or 1)
            if t_seq not in seen_turns:
                seen_turns.add(t_seq)
                first_pass.append(entry)
            else:
                rest_pass.append(entry)
        chosen = (first_pass + rest_pass)[:milestone_cap]
    else:
        chosen = per_turn_picks

    chosen_sorted = sorted(chosen, key=lambda x: x[1])
    pinned_pairs = list(chosen_sorted)
    # Iteratively drop trailing pinned entries that fall inside the expanded
    # recent tail until fixed point so pinned and recent are strictly disjoint.
    while pinned_pairs:
        recent_budget = max(1, max_entries - len(pinned_pairs))
        recent_start = max(0, len(findings) - recent_budget)
        if pinned_pairs[-1][1] >= recent_start:
            pinned_pairs.pop()
        else:
            break

    pinned = [item for _, _, item in pinned_pairs]
    recent_budget = max(1, max_entries - len(pinned))
    recent = findings[-recent_budget:]
    return pinned, recent


def format_session_log(
    findings: list[dict],
    *,
    max_entries: int = MAX_FINDINGS_IN_PROMPT,
    available_tools: Optional[set[str]] = None,
) -> str:
    """Render the findings ledger as a ``[SESSION LOG]`` block.

    When ``len(findings)`` exceeds ``max_entries`` (for normal prompt caps
    ``>= 10``), pins up to 12 high-salience milestone findings from earlier
    turns ahead of the recent tail so a single 30-call loop turn never wipes
    out receptor preparation, docking screens, or SAR correlations from Turn 1.
    """
    if not findings:
        return ""

    if not max_entries or len(findings) <= max_entries:
        kept = findings
        pinned: list[dict] = []
        recent = kept
    elif max_entries < 10:
        kept = findings[-max_entries:]
        pinned = []
        recent = kept
    else:
        pinned, recent = _select_stratified_findings(findings, max_entries)
        # Only count as stratified when pinned comes from an earlier turn than recent[0]
        if pinned and recent and int(pinned[0].get("turn_seq") or 1) == int(
            recent[-1].get("turn_seq") or 1
        ):
            pinned = []
            recent = findings[-max_entries:]
        kept = [*pinned, *recent]

    lines = [
        f"T{finding.get('turn_seq', 1)}.{finding.get('iteration', 0)} "
        f"{finding.get('summary', '')}".rstrip()
        for finding in kept
    ]

    header = "[SESSION LOG]"
    if max_entries and len(findings) > len(kept):
        can_search = (
            available_tools is None or "search_session_history" in available_tools
        )
        search_hint = " - use search_session_history for the rest" if can_search else ""
        if pinned:
            header += (
                f" (showing {len(pinned)} earlier turn milestones + "
                f"the most recent {len(recent)} of {len(findings)} results"
                f"{search_hint})"
            )
        else:
            header += (
                f" (showing the most recent {len(kept)} of {len(findings)} results"
                f"{search_hint})"
            )

    return "\n".join([header, *lines])


def format_active_structure(
    active_pdb_ref: Optional[str],
    storage_state: Optional[dict] = None,
) -> str:
    """Format an [ACTIVE STRUCTURE] block.

    The active reference is the most recently produced/loaded PDB. We
    surface it as informational context so the agent can pick the right
    ``pdb_ref`` for ``structure_query`` without having to scroll back
    through prior tool outputs.
    """
    if not active_pdb_ref:
        return "[ACTIVE STRUCTURE: None - no PDB has been produced or loaded yet]"

    label = ""
    if storage_state:
        for artifact in storage_state.get("artifacts", []):
            if artifact.get("reference") == active_pdb_ref:
                label = artifact.get("description") or ""
                if label and len(label) > MAX_DESCRIPTION_LEN:
                    label = label[: MAX_DESCRIPTION_LEN - 3] + "..."
                break

    if label:
        return f"[ACTIVE STRUCTURE: {active_pdb_ref} -- {label}]"
    return f"[ACTIVE STRUCTURE: {active_pdb_ref}]"


def format_selections(
    selections: list[dict],
    *,
    max_selections: int = MAX_SELECTIONS_IN_PROMPT,
) -> str:
    if not selections:
        return "[SELECTION STATE: No selections available]"

    selections = _current_selections(selections)
    if not selections:
        return "[SELECTION STATE: No selections available]"

    # Selections arrive newest first. The user's own picks go ahead of the
    # agent's probes: a pick is deliberate work, and an agent that ran five
    # queries since must not push it out of a five-entry window. The sort is
    # stable, so each group stays newest first. Roles sort first of all: a role
    # is the user saying what the design is, so a long session of probes must
    # not push it out of the window.
    selections = sorted(
        selections,
        key=lambda sel: (not sel.get("role"), sel.get("provenance") != "user"),
    )

    # Roles are shown in addition to the usual window, not out of it.
    shown = max_selections + _role_count(selections)
    parts = []
    for sel in selections[:shown]:
        ref = sel.get("reference", "unknown")
        atoms = sel.get("atom_count", 0)
        residues = sel.get("residue_count", 0)
        user_made = sel.get("provenance") == "user"
        name = sel.get("name")
        listing = sel.get("residue_listing") or ""
        role = sel.get("role")

        label = f"{name} = " if name else ""
        detail = f"{atoms} atoms, {residues} residues"
        if role:
            detail += f", design role: {_role_text(role, sel.get('role_value'))}"
        if user_made:
            detail += ", picked by the user"
        # The listing says *what* was selected. It is shown for the user's
        # picks and named selections, where the model has no other way to know;
        # for an agent's own MolQL probe it would only repeat the query.
        if listing and (user_made or name or role):
            detail += f": {listing}"
        parts.append(f"{label}{ref} ({detail})")

    suffix = ""
    if len(selections) > shown:
        suffix = f"; ... and {len(selections) - shown} more"

    roles_note = ""
    if any(sel.get("role") for sel in selections):
        roles_note = (
            " | The design roles above are the user's, assigned in the viewer: "
            "pass use_my_roles=true to create_design_spec or validate_design_spec "
            "to design with them, rather than re-deriving them"
        )

    return f"[SELECTION STATE: {'; '.join(parts)}{suffix}{roles_note}]"


def _role_key(sel: dict) -> tuple[str, str]:
    """What a role selection replaces: its role, and its parameter if it has one.

    A parameter that is a string (a Float group, an H-bond kind) distinguishes
    layers; a layout (a dict) is not an identity.
    """
    value = sel.get("role_value")
    return sel["role"], value.strip() if isinstance(value, str) else ""


def _current_selections(selections: list[dict]) -> list[dict]:
    """Drop role selections that were superseded or removed.

    ``selections`` is newest first, so the first one seen for a role is the one
    in force; an empty one removes the role, and is not itself worth showing.
    Selections without a role are untouched.
    """
    seen: set[tuple[str, str]] = set()
    kept = []
    for sel in selections:
        if not sel.get("role"):
            kept.append(sel)
            continue
        key = _role_key(sel)
        if key in seen:
            continue
        seen.add(key)
        if sel.get("atom_count", 0) > 0:
            kept.append(sel)
    return kept


def _role_count(selections: list[dict]) -> int:
    return sum(1 for sel in selections if sel.get("role"))


def _role_text(role: str, value: Any) -> str:
    return f"{role}={value}" if isinstance(value, str) and value else role


def _ledger_tools_exposed() -> bool:
    """Whether the agent can actually call the ledger's read tools.

    A profile that exposes only a sandbox, two oracles and a submit tool gets
    this block -- ``admet_predict`` fills the ledger on its own -- and cannot
    call ``best_candidate``. Telling it to do so names a tool that is not in its
    schema list, which is worse than saying nothing: the instruction that
    matters ("the answer should be one of these") gets attached to an action it
    cannot take.
    """
    try:
        from api.tools.registry import ToolFilter

        return ToolFilter().permits("best_candidate")
    except Exception:  # noqa: BLE001 - a prompt block must not fail a turn
        return True


def format_candidates(
    candidates: list[dict],
    *,
    max_entries: int = MAX_CANDIDATES_IN_PROMPT,
    available_tools: Optional[set[str]] = None,
) -> str:
    """Format a ``[CANDIDATES]`` block: the best molecules found so far.

    Ranked by verdict then fewest violations, because before any score exists
    that is the only ordering available, and the block has to be useful from the
    first molecule onward.

    Kept short deliberately. The block is a reminder that a better molecule
    already exists, not a replacement for ``query_candidates`` -- its job is to
    stop the agent submitting a worse molecule than one it already found, and a
    handful of rows does that.

    Args:
        candidates: Ledger rows with ``smiles``, ``passed``, ``failures``.
        max_entries: How many rows to show.
    """
    if not candidates:
        return ""

    ordered = sorted(
        candidates,
        key=lambda row: (
            0 if row.get("passed") else 1,
            len(row.get("failures") or []),
            row.get("smiles") or "",
        ),
    )
    kept = ordered[:max_entries] if max_entries else ordered

    lines = []
    for row in kept:
        smiles = row.get("smiles") or ""
        if len(smiles) > MAX_CANDIDATE_SMILES_LEN:
            smiles = smiles[: MAX_CANDIDATE_SMILES_LEN - 3] + "..."
        passed = row.get("passed")
        if passed is None:
            verdict = "ungated"
        elif passed:
            verdict = "passes"
        else:
            failures = row.get("failures") or []
            verdict = f"fails {len(failures)}" if failures else "fails"
        scores = row.get("scores") or {}
        detail = ""
        if isinstance(scores, dict) and scores:
            shown = list(scores.items())[:2]
            detail = " | " + ", ".join(
                f"{name}={value:.2f}"
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else f"{name}={value}"
                for name, value in shown
            )
        lines.append(f"{smiles} [{verdict}]{detail}")

    passing = sum(1 for row in candidates if row.get("passed"))
    truncated = bool(max_entries and len(ordered) > len(kept))

    ledger_exposed = (
        ("best_candidate" in available_tools)
        if available_tools is not None
        else _ledger_tools_exposed()
    )
    if ledger_exposed:
        instruction = "Call best_candidate before you commit to an answer"
        if truncated:
            instruction = (
                "Call query_candidates for the rest and best_candidate before "
                "you commit to an answer"
            )
    else:
        # No read tools here, so this block is the whole ledger view. Say what
        # it is for instead of naming a call that is not available.
        instruction = (
            "every molecule a scoring tool has measured this session -- your "
            "answer should be one of them, so compare against this before you "
            "commit"
        )
        if truncated:
            instruction += "; keep your own full table with aevom.remember_candidates"

    header = f"[CANDIDATES: {len(candidates)} considered, {passing} passing"
    if truncated:
        header += f", showing {len(kept)}"
    header += f". {instruction}]"

    return "\n".join([header, *lines])


def format_exclusions(
    exclusions: list[dict],
    *,
    max_entries: int = MAX_EXCLUSIONS_IN_PROMPT,
) -> str:
    """Format an ``[EXCLUSIONS]`` block: what has been disqualifying candidates.

    Phrased as instructions rather than statistics, and placed in the envelope
    rather than left in the transcript, because the point is to change the *next*
    enumeration. A rule the agent has to scroll back to find is a rule it will
    rediscover the hard way.

    Args:
        exclusions: Derived rules, most prolific first, each with ``describe``
            already rendered into ``description``.
        max_entries: How many rules to show.
    """
    if not exclusions:
        return ""

    kept = exclusions[:max_entries] if max_entries else exclusions
    lines = [
        rule.get("description") or rule.get("feature") or ""
        for rule in kept
        if rule.get("description") or rule.get("feature")
    ]
    if not lines:
        return ""

    header = (
        "[EXCLUSIONS: derived from candidates that already failed. "
        "Screen your next enumeration against these before scoring it]"
    )
    return "\n".join([header, *lines])


def format_tool_budgets(tool_budgets: list[dict]) -> str:
    """Format a ``[TOOL BUDGET]`` block from budget states.

    Spend is only useful to an agent while it still has some, so the block leads
    with what is left rather than what was used, and names exhausted tools
    explicitly instead of showing a zero the agent has to interpret.

    Args:
        tool_budgets: Dicts with ``tool_name``, ``limit`` and ``used``, most
            depleted first.
    """
    if not tool_budgets:
        return ""

    parts = []
    batched = []
    for entry in tool_budgets:
        tool = entry.get("tool_name", "unknown")
        limit = int(entry.get("limit", 0))
        used = int(entry.get("used", 0))
        remaining = max(0, limit - used)
        if remaining == 0:
            parts.append(f"{tool} exhausted ({used}/{limit})")
        else:
            parts.append(f"{tool} {remaining} of {limit} left")
        if entry.get("batch_argument") and remaining:
            batched.append((tool, entry["batch_argument"]))

    advice = "spend the remaining calls on your best candidates; an exhausted tool will refuse"
    if batched:
        # The unit is the call, not the molecule, and knowing that is worth more
        # than the count: one admet_predict scoring thirty candidates costs the
        # same one call as scoring one. Agents reliably miss this and spend a
        # fifteen-call budget on fifteen molecules.
        how = "; ".join(f"{tool} takes a list in `{argument}`" for tool, argument in batched)
        advice += (
            f". A call is the unit, not an item: {how}, so one call over every "
            "candidate costs the same as one call over a single candidate -- "
            "batch rather than looping"
        )

    return f"[TOOL BUDGET: {'; '.join(parts)} -- {advice}]"


def format_nim_notices(nim_notices: list[dict]) -> str:
    """Format a ``[NIM STATE]`` line for NIMs registered but not yet confirmed.

    An unconfirmed NIM's tools are withheld from the model, so without this the
    model cannot tell "no such tool exists" from "the user has not switched it
    on", and falls back to a different tool without saying why.

    Args:
        nim_notices: Dicts with ``name`` and ``tools`` (the tool names the NIM
            would contribute once confirmed).
    """
    if not nim_notices:
        return ""
    parts = []
    for notice in nim_notices:
        name = notice.get("name") or "NIM"
        tools = [str(t) for t in notice.get("tools") or []]
        offered = f" (would add {', '.join(tools)})" if tools else ""
        parts.append(f"{name} NIM registered but not confirmed{offered}")
    return (
        f"[NIM STATE: {'; '.join(parts)}. Its tools are unavailable to you until "
        "the user confirms it (Tool Manager, \"Review & enable\"); ask the user to "
        "confirm it rather than substituting another tool without saying so]"
    )


def format_job_notices(job_notices: list[dict]) -> str:
    """Format a ``[JOBS FINISHED]`` line for background jobs that ended since the last turn.

    Without it the agent learns a long run finished only if it thinks to call
    job_status, and the user is left to notice the Task strip.

    Args:
        job_notices: Dicts with ``id``, ``job_type``, ``status``, and
            ``error`` or ``trajectory_ref``.
    """
    if not job_notices:
        return ""
    parts = []
    for notice in job_notices:
        part = f"{notice.get('job_type') or 'job'} {notice.get('id')} {notice.get('status')}"
        if notice.get("status") == "completed" and notice.get("poses_ref"):
            refs = [f"poses {notice['poses_ref']}"]
            if notice.get("scores_ref"):
                refs.append(f"scores {notice['scores_ref']}")
            part += f" ({', '.join(refs)})"
        elif notice.get("status") == "completed" and notice.get("trajectory_ref"):
            part += f" (trajectory {notice['trajectory_ref']})"
        elif notice.get("error"):
            part += f" ({_one_line_note(notice['error'])})"
        parts.append(part)
    return (
        f"[JOBS FINISHED: {'; '.join(parts)}. Mention this to the user if they have not seen it; "
        "job_status gives the details]"
    )


def _one_line_note(text: str, limit: int = 160) -> str:
    line = " ".join(str(text).split())
    return line if len(line) <= limit else line[: limit - 3] + "..."


def build_envelope(
    viewer_state: dict,
    storage_state: dict,
    selections: list[dict],
    active_pdb_ref: Optional[str] = None,
    findings: Optional[list[dict]] = None,
    tool_budgets: Optional[list[dict]] = None,
    candidates: Optional[list[dict]] = None,
    exclusions: Optional[list[dict]] = None,
    nim_notices: Optional[list[dict]] = None,
    job_notices: Optional[list[dict]] = None,
    available_tools: Optional[set[str]] = None,
) -> str:
    """Render the dynamic state sections, beginning with ``ENVELOPE_PREFIX``.

    The one renderer behind both the standalone envelope message and the
    legacy system-prompt suffix, so the two cannot disagree about content.

    The envelope must begin with ``[VIEWER STATE:``. Both sides locate it by
    that prefix, so a block placed ahead of it would survive replacement and
    accumulate a stale copy every turn.

    Args:
        viewer_state: What is loaded in the viewer.
        storage_state: What artifacts exist.
        selections: Available structure selections.
        active_pdb_ref: Most recently produced PDB, training only.
        findings: Ledger rows for the ``[SESSION LOG]`` block. Everything else
            here is current state; this is the only part that is memory.
        tool_budgets: Remaining call budgets, omitted entirely when no budget is
            configured -- a deployment without budgets should not carry a block
            saying so.
        candidates: Candidate ledger rows. Like the session log this is memory
            rather than current state, and for the same reason it belongs in the
            envelope: it holds comparisons the trajectory cannot be trusted to
            still contain.
        exclusions: Rules derived from candidates that already failed.
        nim_notices: NIMs registered for the session but not yet confirmed, so
            their tools are withheld. Omitted when there are none.
        job_notices: Background jobs that finished since the last turn.
            Omitted when there are none.
    """
    state_parts: list[str] = []

    if viewer_state and not viewer_state.get("is_empty", True):
        state_parts.append(format_viewer_state(viewer_state))
    else:
        state_parts.append("[VIEWER STATE: Empty - no structures loaded]")

    if storage_state and not storage_state.get("is_empty", True):
        state_parts.append(
            format_storage_state(storage_state, available_tools=available_tools)
        )
    else:
        state_parts.append("[STORAGE STATE: Empty - no artifacts stored]")

    if findings:
        state_parts.append(
            format_session_log(findings, available_tools=available_tools)
        )

    if candidates:
        state_parts.append(
            format_candidates(candidates, available_tools=available_tools)
        )

    if exclusions:
        state_parts.append(format_exclusions(exclusions))

    if active_pdb_ref is not None:
        state_parts.append(format_active_structure(active_pdb_ref, storage_state))

    if selections:
        state_parts.append(format_selections(selections))
    else:
        state_parts.append("[SELECTION STATE: No selections available]")

    if tool_budgets:
        state_parts.append(format_tool_budgets(tool_budgets))

    if nim_notices:
        state_parts.append(format_nim_notices(nim_notices))

    if job_notices:
        state_parts.append(format_job_notices(job_notices))

    return "\n".join(state_parts)


def build_envelope_message(*args: Any, **kwargs: Any) -> str:
    """The envelope as the text of its own trailing message.

    Takes exactly :func:`build_envelope`'s arguments. Production's assembler
    and the training rollout both call this, so the observation is the same
    text in the same place on both sides.
    """
    return f"{build_envelope(*args, **kwargs)}\n{ENVELOPE_FOOTER}"


def inject_state_into_prompt(base_prompt: str, *args: Any, **kwargs: Any) -> str:
    """Append the envelope to a system prompt.

    The pre-trailing-message layout, kept for callers that still need one
    prompt string. The main graph and the training rollout send
    :func:`build_envelope_message` as its own message instead; appending it
    here makes every call a prefix-cache miss from this point on. Takes
    :func:`build_envelope`'s arguments after ``base_prompt``.
    """
    return f"{base_prompt}\n\n{build_envelope(*args, **kwargs)}"


__all__ = [
    "ENVELOPE_FOOTER",
    "ENVELOPE_PREFIX",
    "INJECTION_SENTINEL",
    "build_envelope",
    "build_envelope_message",
    "is_envelope_text",
    "MAX_CANDIDATES_IN_PROMPT",
    "MAX_CANDIDATE_SMILES_LEN",
    "MAX_DESCRIPTION_LEN",
    "MAX_EXCLUSIONS_IN_PROMPT",
    "MAX_FINDINGS_IN_PROMPT",
    "MAX_SELECTIONS_IN_PROMPT",
    "MAX_STORAGE_ARTIFACTS_IN_PROMPT",
    "format_active_structure",
    "format_job_notices",
    "format_nim_notices",
    "format_selections",
    "format_session_log",
    "format_candidates",
    "format_exclusions",
    "format_storage_state",
    "format_tool_budgets",
    "format_viewer_state",
    "inject_state_into_prompt",
]
