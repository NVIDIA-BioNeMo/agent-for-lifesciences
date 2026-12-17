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

"""Selectivity workflow subgraph: one ligand set, two homologous receptors.

  Resolve both pockets -> freeze one protocol -> dock both sides -> profile
  contacts -> rank on the difference

Trigger: "selective for X over Y", "counter-screen", "is this on-target?".

Why this one is not an agent loop like its four neighbours. A selectivity score
is a *difference* of two docking runs, so it only means something if both runs
used the same box size, the same exhaustiveness and the same ligand conformer.
``vina_dock`` takes all of those as ordinary arguments with defaults, and a model
choosing them one call at a time will eventually choose differently on the second
call. Nothing errors when it does: a 20 A box on one side and a 24 A box on the
other yields a plausible number that is an artifact of the box, and no amount of
reading the result afterwards can distinguish that from docking noise.

So the measurement is a plain Python node. The model is still here, and still
does what models are good at -- saying which structures to use, reading the
contacts, deciding what the result means -- but it does not get a vote on the
protocol. See :mod:`api.graph.workflows.pocket` for the matching argument about
pocket identity, which is the other input a score cannot be checked against
after the fact.
"""

from __future__ import annotations

import logging
import os
from typing import Annotated, Any, Literal, Optional

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from api.graph.workflows.pocket import (
    DEFAULT_LINING_RADIUS,
    Correspondence,
    PocketCenter,
    PocketError,
    compare_linings,
    ligand_center,
    parse_structure,
    pocket_lining,
    numbering_is_shared,
    receptor_pdb,
    residue_center,
    shared_waters,
)

logger = logging.getLogger(__name__)

# The protocol. The default rather than a fixed rule: `protocol_overrides`
# lets a caller change it, and the property that makes a difference of two
# docking scores readable is not that the numbers are frozen globally but
# that both sides of one comparison used the same ones.
#
# The box was 22 A, on the reasoning that it has to hold the same volume
# around two pockets whose side chains differ and that a box sized to one is
# a box that clips the other. Redocking says that is too generous. On nine
# BET co-crystals -- four domain-selective probes, both bromodomains, each
# compound back into its own structure with the conserved waters kept -- the
# recovery rate against box size is:
#
#     10 A  3/9      14 A  9/9      18 A  7/9      26 A  6/9
#     12 A  6/9      16 A  9/9      22 A  7/9
#
# 16 A recovers every pose at a mean of 1.21 A, which is the figure the
# bromodomain literature reports for docking with the conserved network
# (1.06 A, against 1.84 A dry). At 22 A the extra room lets a decoy basin
# out-score the native one: GSK046 goes from 0.79 A at 16 A to 9.00 A at
# 18 A and stays there, and one pose flips between 1.7 and 8.4 A across
# identical runs, which is what sitting on a basin boundary looks like.
#
# 16 rather than 14, though 14 scored marginally better on the mean: the
# largest ligand in that set spans 14.6 A, so a 14 A box is already smaller
# than a ligand it has to hold, and the compounds this gets pointed at are
# larger than the probes. Below the ligand's own span the box stops being a
# search region and starts being a restraint -- which is why 10 A fails.
#
# The evidence is nine poses from one protein family, so it is a better
# default rather than a settled constant. The CACHE #7 PGK pocket is the
# case on the other side: 22 A and 16 A agreed there to within 0.05 A.
#
# Exhaustiveness is above the default 16 because the quantity of interest is
# a difference of two scores, so each one's own sampling noise enters twice.
PROTOCOL: dict[str, Any] = {
    "size_x": 16.0,
    "size_y": 16.0,
    "size_z": 16.0,
    "exhaustiveness": 32,
    "seed": 42,
    # Flipped to False by `_hydrate` when it manages to put the conserved
    # waters back into both receptors. It lives in the protocol rather than
    # beside each receptor for the same reason the box does: read from one
    # place, the two sides cannot disagree about it.
    "remove_water": True,
}

#: Numeric protocol keys a caller may override, with inclusive bounds.
OVERRIDABLE: dict[str, tuple[float, float]] = {
    "size_x": (6.0, 126.0),
    "size_y": (6.0, 126.0),
    "size_z": (6.0, 126.0),
    "exhaustiveness": (1, 64),
    "ph": (1.0, 14.0),
}

#: Non-numeric protocol keys a caller may override (validated explicitly below).
#: Deliberately excludes ``remove_water``: crystal-water retention is decided
#: jointly from conserved-water analysis so both sides always match.
_OVERRIDABLE_SCORING = frozenset({"vina", "vinardo", "ad4"})
_OVERRIDABLE_SEARCH_MODES = frozenset({"fast", "balanced", "detail", "default"})
_OVERRIDABLE_BOOL_KEYS = frozenset({"hydrate", "ionize", "gnina_rescore"})
_OVERRIDABLE_EXTRA_KEYS = frozenset(
    {"scoring", "search_mode", "flex_residues", *_OVERRIDABLE_BOOL_KEYS}
)
ALL_OVERRIDABLE_KEYS: frozenset[str] = frozenset(OVERRIDABLE) | _OVERRIDABLE_EXTRA_KEYS


def protocol_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate a caller's protocol changes, or say why they were refused.

    Refusing loudly matters more here than it usually does. Both sides of the
    comparison take their numbers from one dict, so a silently dropped
    override does not produce a wrong answer -- it produces the default
    answer, labelled as though it were the one that was asked for, and the
    report quotes the protocol it actually used.
    """
    out: dict[str, Any] = {}
    for key, value in (raw or {}).items():
        if key not in ALL_OVERRIDABLE_KEYS:
            raise ValueError(
                f"{key!r} is not an overridable part of the protocol. "
                f"Overridable: {', '.join(sorted(ALL_OVERRIDABLE_KEYS))}."
            )
        if value is None:
            continue
        if key in OVERRIDABLE:
            low, high = OVERRIDABLE[key]
            if isinstance(value, bool):
                raise ValueError(f"{key} must be a number, not {value!r}")
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a number, not {value!r}") from None
            if not low <= number <= high:
                raise ValueError(
                    f"{key} must be between {low:g} and {high:g}, not {number:g}"
                )
            out[key] = int(number) if key == "exhaustiveness" else number
        elif key == "scoring":
            val = str(value).strip().lower()
            if val not in _OVERRIDABLE_SCORING:
                raise ValueError(
                    f"scoring must be one of {sorted(_OVERRIDABLE_SCORING)}, not {value!r}"
                )
            out[key] = val
        elif key == "search_mode":
            val = str(value).strip().lower()
            if val not in _OVERRIDABLE_SEARCH_MODES:
                raise ValueError(
                    f"search_mode must be one of {sorted(_OVERRIDABLE_SEARCH_MODES)}, not {value!r}"
                )
            out[key] = val
        elif key in _OVERRIDABLE_BOOL_KEYS:
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean, not {value!r}")
            out[key] = value
        elif key == "flex_residues":
            if not isinstance(value, list) or not all(
                isinstance(item, str) and item.strip() for item in value
            ):
                raise ValueError(
                    f"flex_residues must be a list of non-empty residue strings (e.g. ['A:TYR242']), not {value!r}"
                )
            out[key] = [item.strip() for item in value]
    return out

# One conformer, generated once, docked into both receptors. Vina samples
# torsions itself, so this fixes the starting geometry rather than the pose --
# but a different starting geometry is still a different search, and the whole
# point here is that only the receptor differs.
#
# The value is the rdkit service's own ETKDGv3 seed (services/rdkit/app/
# molecule.py), named here because the report quotes it as part of the
# protocol. Generation goes through that service rather than through
# python_execute: the sandbox rejects attribute assignment, so `params.
# randomSeed = x` raises there and an unseeded embedding is the one thing this
# step must not produce.
CONFORMER_SEED = 42

# Docking is minutes per ligand per side, so this is two-sided. Past it the
# workflow would exhaust its wall clock rather than its iteration budget, and
# report nothing at all rather than a short table.
MAX_LIGANDS = 24

# How much of the work the ledger and the report can lose before the run is not
# worth interpreting.
MIN_SCORED_FRACTION = 0.5


WORKFLOW_DESCRIPTION = (
    "Score a set of molecules for selectivity between two homologous protein "
    "targets by docking every molecule into both under one identical protocol. "
    "Resolves the corresponding pocket in each structure, proves the two "
    "pockets correspond before measuring anything, docks each ligand into both "
    "receptors with the same box and the same conformer, profiles which pocket "
    "residues each pose contacts, and ranks on the difference. Use this "
    "whenever the question is 'selective for X over Y' rather than 'does this "
    "bind X' -- counter-screening, paralog selectivity, off-target triage. For "
    "a single target, use run_docking_workflow instead.\n\n"
    "Unlike the other workflows this one takes typed arguments rather than a "
    "sentence, because its first step is a measurement and a box centre cannot "
    "be read out of prose.\n\n"
    "- ligands: the SMILES to score, at most "
    f"{MAX_LIGANDS} per call (each is docked twice).\n"
    "- target_label / counter_label: what to call the two proteins, e.g. "
    "'PGK2' and 'PGK1'. The on-target goes first.\n"
    "- target_pdb_id / counter_pdb_id: PDB entries to fetch, or pass "
    "target_ref / counter_ref for structures already in storage.\n"
    "- target_pocket_ligand / counter_pocket_ligand: the residue name of a "
    "bound ligand that marks the pocket, e.g. 'ATP'. This is the best anchor: "
    "the box is centred on it, on its adenine when it has one. Required "
    "whenever the structure holds more than one ligand, since the workflow "
    "refuses to guess between them.\n"
    "- target_pocket_residues / counter_pocket_residues: residue numbers to "
    "centre on instead, for an apo structure. These must be read off that "
    "entry -- PDB numbering is per-entry, and the same protein deposited twice "
    "often differs by an offset.\n"
    f"- box_size: the docking box edge in angstrom, default {PROTOCOL['size_x']:.0f}. "
    "Raise it only for a ligand too large for that, and know what you are "
    "trading: redocking on BET bromodomains recovers every pose at 16 A and "
    "loses two of nine at 22 A, because the extra room lets a decoy basin "
    "out-score the real one. Below a ligand's own longest dimension the box "
    "stops being a search region and becomes a restraint.\n"
    f"- exhaustiveness: search effort, default {PROTOCOL['exhaustiveness']}.\n\n"
    "Both sides of the comparison always use whichever values apply, so an "
    "override changes the protocol rather than breaking the pairing.\n\n"
    "The workflow checks that the two boxes are on corresponding pockets "
    "before docking anything, and refuses to report a difference of scores "
    "across two different sites."
)


class SelectivityState(TypedDict):
    """The four workflow state keys, plus everything the measurement needs.

    ``protocol``, ``receptors`` and ``correspondence`` are written once by
    ``intake`` and read-only afterwards. That is the invariant the whole module
    exists to hold, and :func:`_dock_one_side` asserts it rather than trusting
    it.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    viewer_state: dict
    storage_state: dict
    selections: list[dict]
    findings: list[dict]
    tool_budgets: list[dict]
    candidates: list[dict]
    exclusions: list[dict]
    request_id: str
    session_id: str

    inputs: dict
    protocol: dict
    receptors: dict
    correspondence: dict
    hydration: dict
    conformers: list[dict]
    paired_scores: list[dict]
    blocked: str


SELECTIVITY_SYSTEM = """You are closing out the Selectivity workflow.

The measurement has already run. Both receptors were docked under one frozen
protocol, with the same conformer of each ligand, into pockets that were checked
to correspond before anything was scored. You did not choose any of that and you
cannot re-run it; your job is to read what came back and say what it means.

The report below is the result. Work from it, not from memory.

How to read it:
- `delta` is on-target score minus off-target score, both in kcal/mol. More
  negative means more selective for the on-target. Around zero means the
  molecule does not distinguish the two.
- A delta is only an argument for selectivity if the pose also engages a
  position where the two pockets actually differ. The report names those
  positions and says which poses touch them. A large delta with no differential
  contact is a scoring artifact, and you must say so rather than report the
  number alone.
- Vina scores carry roughly 1 kcal/mol of noise each, and a delta is a
  difference of two, so treat anything inside about 1.5 kcal/mol as a tie. Do
  not rank within the noise.
- Rows marked `failed` were not measured. Never infer a one-sided result from
  them.

What to do:
1. Say which molecules are selective, by how much, and on what structural
   grounds -- name the residues.
2. Call `plip_interactions` or `align_to_reference` on specific pose references
   when a delta needs explaining. The pose refs are in the report.
3. Call `visualize_pdb` on the most selective pose so the result can be seen.
4. Every scored row is already in the candidate ledger under
   `selectivity_delta`; do not re-record it. Use `query_candidates` or
   `best_candidate` if you want to compare against earlier rounds.
5. Finish with a short written conclusion. State the caveats you found rather
   than a clean story you did not measure.
"""


# --------------------------------------------------------------------------
# Calling registry tools from a deterministic node
# --------------------------------------------------------------------------


async def _run_tool(tool_name: str, arguments: dict[str, Any]) -> Any:
    """Execute a registry tool from a plain node, as the ToolNode path would.

    Goes through ``ToolRegistry.execute`` rather than the service clients so the
    call is budgeted, traced and -- the part that matters here -- filed in the
    findings ledger, which is how a number measured inside a subgraph reaches
    the parent at all. Also pushes the same start/end events the agent path
    emits, so a half-hour of docking is visible on the timeline instead of
    looking like a hung workflow.
    """
    from api.graph.tools import (
        _graph_request_id_ctx,
        _graph_session_id_ctx,
        _graph_storage_ctx,
        get_workflow_event_queue,
    )
    from api.tools.registry import get_registry

    registry = get_registry()
    queue = get_workflow_event_queue()
    tool = registry.get(tool_name)

    call_id = f"selectivity-{tool_name}-{id(arguments):x}"
    if queue is not None:
        queue.put_nowait(
            {
                "workflow_tool_call_start": {
                    "id": call_id,
                    "name": tool_name,
                    "args": arguments,
                    "summary": (
                        tool.format_summary(arguments)
                        if tool
                        else f"{tool_name} called"
                    ),
                }
            }
        )

    result = await registry.execute(
        tool_name,
        arguments,
        storage=_graph_storage_ctx.get(),
        session_id=_graph_session_id_ctx.get(),
        request_id=_graph_request_id_ctx.get(),
    )

    if queue is not None:
        response = result.to_tool_response()
        queue.put_nowait(
            {
                "workflow_tool_call_end": {
                    "id": call_id,
                    "name": tool_name,
                    "success": not _is_error(result),
                    "output_preview": response,
                }
            }
        )
    return result


def _is_error(result: Any) -> bool:
    from api.tools.base import ContentType

    return getattr(result, "content_type", None) == ContentType.ERROR


def _error_text(result: Any) -> str:
    return str(getattr(result, "data", "unknown error"))


async def _load(reference: str) -> bytes:
    from api.graph.tools import _graph_storage_ctx

    storage = _graph_storage_ctx.get()
    if storage is None:
        raise PocketError("No storage is bound to this request")
    return await storage.retrieve(reference)


async def _store_pdb(text: str, description: str) -> str:
    return await _store("pdb", text, description)


async def _store_sdf(text: str, description: str) -> str:
    return await _store("sdf", text, description)


async def _store(data_type: str, text: str, description: str) -> str:
    from api.graph.tools import _graph_storage_ctx

    storage = _graph_storage_ctx.get()
    if storage is None:
        raise PocketError("No storage is bound to this request")
    return await storage.store(
        data_type, text.encode("utf-8"), description=description
    )


# --------------------------------------------------------------------------
# intake: resolve both pockets and freeze the protocol
# --------------------------------------------------------------------------


async def _resolve_receptor(side: dict[str, Any]) -> dict[str, Any]:
    """Fetch one receptor and locate its pocket, by a rule that is recorded.

    Two copies come back from the PDB when a bound ligand anchors the pocket:
    the holo one is only read, to find the centre, and the ligand-stripped one
    is what gets docked into. They are the same assembly, so the centre derived
    from one is valid in the other.
    """
    label = side["label"]
    resolved: dict[str, Any] = {"label": label}

    docking_ref = side.get("ref") or ""
    pdb_id = (side.get("pdb_id") or "").strip().upper()
    anchor = (side.get("pocket_ligand") or "").strip().upper()
    residues = side.get("pocket_residues") or []
    chain = (side.get("chain") or "").strip() or None

    if not docking_ref and not pdb_id:
        raise PocketError(f"{label}: give either a pdb_id or a structure ref")

    supplied_ref = bool(docking_ref)
    if supplied_ref:
        holo_ref = docking_ref
    else:
        result = await _run_tool(
            "fetch_and_clean_pdb", {"pdb_id": pdb_id, "keep_ligands": False}
        )
        if _is_error(result):
            raise PocketError(f"{label}: could not fetch {pdb_id}: {_error_text(result)}")
        docking_ref = str(result.data)
        holo_ref = docking_ref
        if anchor:
            holo = await _run_tool(
                "fetch_and_clean_pdb", {"pdb_id": pdb_id, "keep_ligands": True}
            )
            if _is_error(holo):
                raise PocketError(
                    f"{label}: could not fetch {pdb_id} with ligands: {_error_text(holo)}"
                )
            holo_ref = str(holo.data)

    model = parse_structure(await _load(holo_ref), label)
    anchor_atoms = None
    if anchor:
        center = ligand_center(model, anchor, chain)
        anchor_atoms = [
            a.coord
            for ch in model
            if chain is None or ch.id == chain
            for r in ch
            if r.get_resname().strip().upper() == anchor
            for a in r
        ]
    elif residues:
        center = residue_center(model, [int(n) for n in residues], chain)
    else:
        # No anchor named: only unambiguous when the structure holds exactly one
        # nucleotide, and ligand_center refuses rather than picking otherwise.
        center = ligand_center(model, None, chain)

    if supplied_ref:
        # The caller brought their own structure, so nothing has removed the
        # crystal ligand from it. Docking into an occupied pocket scores the
        # leftover density rather than the candidate, and it would do so
        # silently, so the receptor is stripped here instead.
        stripped = receptor_pdb(model)
        docking_ref = await _store_pdb(
            stripped, f"{label} receptor, hetero atoms removed for docking"
        )
        docking_model = parse_structure(stripped, label)
    else:
        docking_model = (
            model
            if holo_ref == docking_ref
            else parse_structure(await _load(docking_ref), label)
        )

    lining = pocket_lining(docking_model, center, DEFAULT_LINING_RADIUS, chain)
    if not lining:
        raise PocketError(
            f"{label}: no residues within {DEFAULT_LINING_RADIUS} A of "
            f"{center.describe()}. The centre is not in a pocket."
        )

    resolved.update(
        {
            "ref": docking_ref,
            "holo_ref": holo_ref,
            "pdb_id": pdb_id,
            "center": center,
            "lining": lining,
            # Kept only for the correspondence and water checks below, both of
            # which read atoms outside the pocket. `model` is the stripped copy
            # that gets docked; `holo_model` still has the waters, and taking
            # the former by mistake reports a bone-dry structure that is not.
            # Both are dropped by _receptor_dict before anything reaches state.
            "model": docking_model,
            "holo_model": model,
            "anchor_atoms": anchor_atoms,
            "chain": chain,
        }
    )
    return resolved


async def intake_node(state: SelectivityState) -> dict:
    """Locate both pockets, check they are one pocket, and freeze the protocol."""
    inputs = state.get("inputs") or {}
    ligands = [s.strip() for s in (inputs.get("ligands") or []) if s and s.strip()]
    if not ligands:
        return {"blocked": "No ligands were given, so there was nothing to score."}
    if len(ligands) > MAX_LIGANDS:
        return {
            "blocked": (
                f"{len(ligands)} ligands exceeds the {MAX_LIGANDS} this workflow "
                "docks in one call -- every ligand is docked twice, and the run "
                "would time out before reporting anything. Split the set."
            )
        }

    try:
        target = await _resolve_receptor(inputs["target"])
        counter = await _resolve_receptor(inputs["counter"])
    except PocketError as exc:
        return {"blocked": str(exc)}
    except Exception as exc:  # noqa: BLE001 - intake must report, not raise
        logger.exception("Selectivity intake failed")
        return {"blocked": f"Could not set up the comparison: {exc}"}

    try:
        hydration = await _hydrate(target, counter)
    except PocketError as exc:
        hydration = {"kept": 0, "note": f"Receptors left dry: {exc}"}
    except Exception as exc:  # noqa: BLE001 - dry is a worse result, not a failure
        logger.warning("Could not keep conserved waters", exc_info=True)
        hydration = {"kept": 0, "note": f"Receptors left dry: {exc}"}

    correspondence = compare_linings(
        target["lining"],
        counter["lining"],
        target["label"],
        counter["label"],
        model_a=target.get("model"),
        model_b=counter.get("model"),
        chain_a=target.get("chain"),
        chain_b=counter.get("chain"),
    )
    if not correspondence.holds:
        return {
            "blocked": (
                f"The two boxes are not on the same pocket. {correspondence.describe()} "
                "A difference of docking scores across two different sites is not a "
                "selectivity measurement, so nothing was docked. Check which ligand "
                "or residues anchor each pocket."
            ),
            "correspondence": _correspondence_dict(correspondence),
        }

    protocol = dict(PROTOCOL)
    try:
        protocol.update(protocol_overrides(inputs.get("protocol_overrides") or {}))
    except ValueError as exc:
        return {"blocked": str(exc)}
    if hydration.get("kept"):
        protocol["remove_water"] = False

    return {
        "ligands": ligands,
        "protocol": protocol,
        "receptors": {
            "target": _receptor_dict(target),
            "counter": _receptor_dict(counter),
        },
        "correspondence": _correspondence_dict(correspondence),
        "hydration": hydration,
    }


async def _hydrate(target: dict[str, Any], counter: dict[str, Any]) -> dict[str, Any]:
    """Put the conserved site waters back into both receptors, or neither.

    Docking this pocket dry is measurably wrong -- see the note on waters in
    :mod:`api.graph.workflows.pocket` -- but adding water to one side only
    would be worse than leaving both dry, because the resulting delta would
    be reporting a difference in hydration rather than in protein. So this
    either succeeds for both receptors or changes nothing.
    """
    if not numbering_is_shared(
        target["holo_model"],
        counter["holo_model"],
        target.get("chain"),
        counter.get("chain"),
    ):
        raise PocketError(
            "the two entries do not share a residue numbering, so their waters "
            "cannot be matched"
        )

    keep_target, keep_counter = shared_waters(
        target["holo_model"],
        target["center"],
        counter["holo_model"],
        counter["center"],
        target.get("chain"),
        counter.get("chain"),
        anchor_a=target.get("anchor_atoms"),
        anchor_b=counter.get("anchor_atoms"),
    )
    if not keep_target or len(keep_target) != len(keep_counter):
        raise PocketError(
            f"no water is present in both pockets "
            f"({len(keep_target)} and {len(keep_counter)} matched)"
        )

    prepared = {}
    for side, kept in ((target, keep_target), (counter, keep_counter)):
        prepared[side["label"]] = await _store_pdb(
            receptor_pdb(side["holo_model"], kept),
            f"{side['label']} receptor with {len(kept)} conserved waters",
        )

    # Only now, once both sides have a receptor, is either swapped in.
    target["ref"] = prepared[target["label"]]
    counter["ref"] = prepared[counter["label"]]
    return {
        "kept": len(keep_target),
        "note": (
            f"{len(keep_target)} water(s) conserved between the two pockets "
            "were kept in both receptors."
        ),
    }


def _receptor_dict(resolved: dict[str, Any]) -> dict[str, Any]:
    """One receptor, reduced to what graph state can carry.

    The parsed models are deliberately left behind: they are Biopython objects
    held only for the correspondence and water checks in ``intake``, and
    nothing downstream should be reaching into a structure rather than the
    measurements taken from it.
    """
    center: PocketCenter = resolved["center"]
    return {
        "label": resolved["label"],
        "ref": resolved["ref"],
        "holo_ref": resolved["holo_ref"],
        "pdb_id": resolved.get("pdb_id", ""),
        "center": list(center.as_tuple()),
        "center_rule": center.rule,
        "center_source": center.source,
        "lining": [
            {"chain": r.chain, "number": r.number, "name": r.name}
            for r in resolved["lining"]
        ],
    }


def _correspondence_dict(correspondence: Correspondence) -> dict[str, Any]:
    return {
        "identity": correspondence.identity,
        "matched": correspondence.matched,
        "aligned": correspondence.aligned,
        "holds": correspondence.holds,
        "summary": correspondence.describe(),
        # The positions where the two pockets differ. Not a hardcoded residue
        # list: these are measured, and they are the only positions at which a
        # pose can discriminate the two receptors at all.
        "discriminating": [
            {
                "target": {"number": a.number, "name": a.name, "chain": a.chain},
                "counter": {"number": b.number, "name": b.name, "chain": b.chain},
            }
            for a, b in correspondence.substitutions
        ],
    }


# --------------------------------------------------------------------------
# conformers: one geometry per ligand, used on both sides
# --------------------------------------------------------------------------


async def _embed(smiles: str) -> dict[str, Any]:
    """One 3D conformer for one SMILES, from the rdkit service.

    The service embeds with ETKDGv3 at a fixed seed and minimises with MMFF, so
    the same SMILES yields the same geometry on every call. That property is
    the reason this step exists at all.
    """
    import httpx

    base = os.environ.get("RDKIT_SERVICE_URL", "http://rdkit:8000").split(",")[0]
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{base.rstrip('/')}/smiles-to-sdf",
                json={"smiles": smiles, "optimize": True},
            )
            response.raise_for_status()
            payload = response.json()
    except Exception as exc:  # noqa: BLE001 - every failure is a row, not a raise
        return {"smiles": smiles, "error": f"conformer service failed: {exc}"}

    if not payload.get("success") or not payload.get("sdf"):
        return {
            "smiles": smiles,
            "error": payload.get("error") or "no conformer returned",
        }
    return {"smiles": smiles, "sdf": payload["sdf"]}


async def conformers_node(state: SelectivityState) -> dict:
    """Build one 3D conformer per ligand, and store it once.

    Once, and not once per receptor: two embeddings of one SMILES are two
    different molecules as far as a docking search is concerned, and the whole
    claim of this workflow is that nothing differed between the two runs except
    the protein.
    """
    rows: list[dict[str, Any]] = []
    for smiles in state.get("ligands") or []:
        embedded = await _embed(smiles)
        if "error" in embedded:
            rows.append(embedded)
            continue
        try:
            reference = await _store_sdf(embedded["sdf"], f"conformer of {smiles}")
        except Exception as exc:  # noqa: BLE001
            rows.append({"smiles": smiles, "error": f"could not store conformer: {exc}"})
            continue
        rows.append({"smiles": smiles, "ref": reference})

    if not any(row.get("ref") for row in rows):
        reasons = "; ".join(
            f"{row['smiles']}: {row.get('error', 'unknown')}" for row in rows
        )
        return {
            "conformers": rows,
            "blocked": (
                "No ligand produced a 3D conformer, so nothing could be docked. "
                + reasons
            ),
        }
    return {"conformers": rows}


# --------------------------------------------------------------------------
# paired_dock: the measurement
# --------------------------------------------------------------------------


async def _dock_one_side(
    receptor: dict[str, Any],
    ligand_ref: str,
    smiles: str,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Dock one ligand into one receptor under the frozen protocol.

    Every argument except ``receptor_pdb_ref`` comes from ``protocol`` and the
    receptor's recorded centre. Nothing here reads a default, so a protocol key
    going missing raises instead of silently reinstating vina_dock's 20 A box.
    """
    center = receptor["center"]
    arguments = {
        "receptor_pdb_ref": receptor["ref"],
        "ligand_sdf_ref": ligand_ref,
        "center_x": center[0],
        "center_y": center[1],
        "center_z": center[2],
        "size_x": protocol["size_x"],
        "size_y": protocol["size_y"],
        "size_z": protocol["size_z"],
        "exhaustiveness": protocol["exhaustiveness"],
        "remove_water": protocol["remove_water"],
        "seed": protocol.get("seed", CONFORMER_SEED),
        "description": f"{smiles} docked to {receptor['label']}",
    }
    for opt_key in ("scoring", "hydrate", "flex_residues", "search_mode", "ph", "ionize"):
        if opt_key in protocol and protocol[opt_key] is not None:
            arguments[opt_key] = protocol[opt_key]
    result = await _run_tool("vina_dock", arguments)
    if _is_error(result):
        return {"error": _error_text(result)}

    affinity = (result.metadata or {}).get("affinity_kcal_mol")
    if affinity is None:
        return {"error": "docking returned no affinity"}
    return {"score": float(affinity), "pose_ref": str(result.data)}


async def paired_dock_node(state: SelectivityState) -> dict:
    """Dock every ligand into both receptors, same protocol, same conformer.

    A ligand that fails on one side produces a row carrying the reason and no
    delta. Letting it through as a one-sided score would put a number in the
    ledger that looks like a measurement of selectivity and is a measurement of
    one receptor.
    """
    protocol = state["protocol"]
    receptors = state["receptors"]
    target, counter = receptors["target"], receptors["counter"]

    rows: list[dict[str, Any]] = []
    for conformer in state.get("conformers") or []:
        smiles = conformer.get("smiles", "")
        ligand_ref = conformer.get("ref")
        if not ligand_ref:
            rows.append(
                {
                    "smiles": smiles,
                    "status": "failed",
                    "reason": conformer.get("error", "no 3D conformer"),
                }
            )
            continue

        on = await _dock_one_side(target, ligand_ref, smiles, protocol)
        off = await _dock_one_side(counter, ligand_ref, smiles, protocol)

        if "error" in on or "error" in off:
            which = []
            if "error" in on:
                which.append(f"{target['label']}: {on['error']}")
            if "error" in off:
                which.append(f"{counter['label']}: {off['error']}")
            rows.append(
                {
                    "smiles": smiles,
                    "status": "failed",
                    "reason": "; ".join(which),
                    "ligand_ref": ligand_ref,
                }
            )
            continue

        rows.append(
            {
                "smiles": smiles,
                "status": "scored",
                "ligand_ref": ligand_ref,
                "target_score": round(on["score"], 2),
                "counter_score": round(off["score"], 2),
                "delta": round(on["score"] - off["score"], 2),
                "target_pose_ref": on["pose_ref"],
                "counter_pose_ref": off["pose_ref"],
            }
        )

    scored = [r for r in rows if r["status"] == "scored"]
    if not scored:
        return {
            "paired_scores": rows,
            "blocked": (
                "Every ligand failed on at least one receptor, so there is no "
                "selectivity to report. Reasons are in the rows above."
            ),
        }
    return {"paired_scores": rows}


# --------------------------------------------------------------------------
# contacts: does the pose touch a position where the pockets differ?
# --------------------------------------------------------------------------


def _residue_numbers(fingerprint: Any) -> set[int]:
    """Residue numbers out of a PLIP fingerprint (``chain:number:name:family``)."""
    numbers: set[int] = set()
    for entry in fingerprint or []:
        parts = str(entry).split(":")
        if len(parts) < 2:
            continue
        try:
            numbers.add(int(parts[1]))
        except ValueError:
            continue
    return numbers


async def _profile_side(pose_refs: list[str]) -> dict[str, set[int]]:
    """Residues contacted, per pose, for one receptor's poses."""
    if not pose_refs:
        return {}
    result = await _run_tool("plip_interactions", {"structure_refs": pose_refs})
    if _is_error(result):
        logger.warning("PLIP profiling failed: %s", _error_text(result))
        return {}
    fingerprints = (result.metadata or {}).get("fingerprints") or {}
    by_ref: dict[str, set[int]] = {}
    for name, fingerprint in fingerprints.items():
        numbers = _residue_numbers(fingerprint)
        by_ref[str(name)] = numbers
        for ref in pose_refs:
            if ref in str(name):
                by_ref[ref] = numbers
    return by_ref


async def contacts_node(state: SelectivityState) -> dict:
    """Say, per ligand, whether each pose engages a discriminating position.

    The positions are the ones ``intake`` measured as differing between the two
    pockets, not a residue list written down in advance. A delta earned without
    touching any of them is a scoring artifact however large it is, and the
    report has to be able to say which kind it is looking at.
    """
    rows = list(state.get("paired_scores") or [])
    scored = [r for r in rows if r["status"] == "scored"]
    if not scored:
        return {}

    discriminating = state.get("correspondence", {}).get("discriminating") or []
    target_positions = {int(d["target"]["number"]) for d in discriminating}
    counter_positions = {int(d["counter"]["number"]) for d in discriminating}

    target_contacts = await _profile_side([r["target_pose_ref"] for r in scored])
    counter_contacts = await _profile_side([r["counter_pose_ref"] for r in scored])

    updated: list[dict[str, Any]] = []
    for row in rows:
        if row["status"] != "scored":
            updated.append(row)
            continue
        on = target_contacts.get(row["target_pose_ref"])
        off = counter_contacts.get(row["counter_pose_ref"])
        enriched = dict(row)
        if on is None and off is None:
            enriched["discriminating_contact"] = None
        else:
            hit_on = sorted(target_positions & (on or set()))
            hit_off = sorted(counter_positions & (off or set()))
            enriched["discriminating_contact"] = {
                "target": hit_on,
                "counter": hit_off,
                "engaged": bool(hit_on or hit_off),
            }
        updated.append(enriched)
    return {"paired_scores": updated}


# --------------------------------------------------------------------------
# record: every measured row reaches the ledger
# --------------------------------------------------------------------------


async def record_node(state: SelectivityState) -> dict:
    """Write the scored rows to the candidate ledger.

    Done here rather than left to the closing agent turn so that a run whose
    last turn wanders still leaves its measurements behind. ``selectivity_delta``
    is a lower-is-better score (see ``api.conversations.candidates``), so
    ``best_candidate`` ranks on it without being told the direction.
    """
    rows = [r for r in (state.get("paired_scores") or []) if r["status"] == "scored"]
    if not rows:
        return {}

    receptors = state["receptors"]
    on_label = receptors["target"]["label"]
    off_label = receptors["counter"]["label"]

    # The protocol this run used, not the module default: they differ when
    # the caller overrode the box or the exhaustiveness, and a note that
    # quotes the default while the numbers came from something else is worse
    # than no note.
    used = state.get("protocol") or PROTOCOL

    candidates = []
    for row in rows:
        contact = row.get("discriminating_contact") or {}
        note = (
            f"Docked into {on_label} and {off_label} under one protocol "
            f"(box {used['size_x']:.0f} A, exhaustiveness "
            f"{used['exhaustiveness']}, conformer seed {CONFORMER_SEED})."
        )
        if contact.get("engaged"):
            note += (
                " Pose engages discriminating positions "
                f"{contact.get('target') or contact.get('counter')}."
            )
        elif contact:
            note += " Pose engages no position where the two pockets differ."
        candidates.append(
            {
                "smiles": row["smiles"],
                "origin": f"selectivity workflow, {on_label} vs {off_label}",
                "scores": {
                    "selectivity_delta": row["delta"],
                    f"affinity_{_slug(on_label)}": row["target_score"],
                    f"affinity_{_slug(off_label)}": row["counter_score"],
                },
                "notes": note,
            }
        )

    result = await _run_tool("record_candidates", {"candidates": candidates})
    if _is_error(result):
        logger.warning("Could not record selectivity rows: %s", _error_text(result))
    return {}


def _slug(label: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in label.strip().lower()) or "target"


# --------------------------------------------------------------------------
# report: the one place a model reads the numbers
# --------------------------------------------------------------------------


def render_report(state: SelectivityState) -> str:
    """The measurement, as text, for the closing agent turn and the caller."""
    blocked = state.get("blocked")
    receptors = state.get("receptors") or {}
    correspondence = state.get("correspondence") or {}
    rows = state.get("paired_scores") or []

    lines: list[str] = []
    on_label = (receptors.get("target") or {}).get("label", "target")
    off_label = (receptors.get("counter") or {}).get("label", "counter")

    if receptors:
        on, off = receptors["target"], receptors["counter"]
        lines.append("Receptors and boxes")
        for side in (on, off):
            centre = ", ".join(f"{v:.2f}" for v in side["center"])
            lines.append(
                f"- {side['label']}: {side['ref']}"
                + (f" ({side['pdb_id']})" if side.get("pdb_id") else "")
                + f", box centred ({centre}) by {side['center_rule']} of "
                f"{side['center_source']}"
            )
        protocol = state.get("protocol") or PROTOCOL
        lines.append(
            f"- Protocol, identical on both sides: box "
            f"{protocol['size_x']:.0f}x{protocol['size_y']:.0f}x"
            f"{protocol['size_z']:.0f} A, exhaustiveness "
            f"{protocol['exhaustiveness']}, conformer seed {CONFORMER_SEED}, "
            f"waters {'stripped' if protocol.get('remove_water', True) else 'kept'}"
        )
        hydration = state.get("hydration") or {}
        if hydration.get("note"):
            lines.append(f"- {hydration['note']}")
            if not hydration.get("kept"):
                lines.append(
                    "  Dry docking of this pocket misplaced two of the three "
                    "CACHE #7 controls by more than 4 A, so treat poses from "
                    "this run with corresponding suspicion."
                )
        lines.append("")

    if correspondence:
        lines.append(correspondence.get("summary", ""))
        discriminating = correspondence.get("discriminating") or []
        if discriminating:
            named = ", ".join(
                f"{d['target']['name']}{d['target']['number']}"
                f"/{d['counter']['name']}{d['counter']['number']}"
                for d in discriminating
            )
            lines.append(
                f"Discriminating positions ({on_label}/{off_label}): {named}. "
                "Only a pose that engages one of these can tell the two receptors apart."
            )
        else:
            lines.append(
                "The two pockets have no differing residue in the lining, so no "
                "pose can discriminate them on contacts alone."
            )
        lines.append("")

    if blocked:
        lines.append(f"The measurement did not run: {blocked}")
        return "\n".join(lines).strip()

    scored = [r for r in rows if r["status"] == "scored"]
    failed = [r for r in rows if r["status"] != "scored"]

    if scored:
        lines.append(
            f"Scored {len(scored)} of {len(rows)} ligands. Negative delta favours "
            f"{on_label}."
        )
        lines.append("")
        lines.append(
            f"{'delta':>7}  {on_label:>9}  {off_label:>9}  {'disc.':>6}  smiles"
        )
        for row in sorted(scored, key=lambda r: r["delta"]):
            contact = row.get("discriminating_contact")
            if contact is None:
                mark = "?"
            elif contact.get("engaged"):
                mark = "yes"
            else:
                mark = "no"
            lines.append(
                f"{row['delta']:>7.2f}  {row['target_score']:>9.2f}  "
                f"{row['counter_score']:>9.2f}  {mark:>6}  {row['smiles']}"
            )
        lines.append("")
        lines.append("Pose references")
        for row in sorted(scored, key=lambda r: r["delta"]):
            lines.append(
                f"- {row['smiles']}: {on_label} {row['target_pose_ref']}, "
                f"{off_label} {row['counter_pose_ref']}"
            )
        lines.append("")

    if failed:
        lines.append(f"Not measured ({len(failed)}):")
        for row in failed:
            lines.append(f"- {row['smiles']}: {row.get('reason', 'unknown')}")
        lines.append("")

    if scored and len(scored) < len(rows) * MIN_SCORED_FRACTION:
        lines.append(
            "Fewer than half the ligands were scored, so this table is a "
            "fragment of the set that was asked about."
        )

    return "\n".join(lines).strip()


# --------------------------------------------------------------------------
# graph
# --------------------------------------------------------------------------


def build_selectivity_graph(llm: Any, tools: list[Any]) -> Any:
    """Build the selectivity workflow subgraph."""
    from api.graph.workflows import build_workflow_assembler

    relevant_names = {
        "plip_interactions",
        "align_to_reference",
        "visualize_pdb",
        "molecule_gates",
        "query_candidates",
        "best_candidate",
        "python_execute",
    }
    workflow_tools = [t for t in tools if t.name in relevant_names]

    llm_with_tools = llm.bind_tools(workflow_tools) if workflow_tools else llm

    async def report_node(state: SelectivityState) -> dict:
        # The measurement report is this run's own system prompt, so the
        # assembler is built per call rather than once with the graph.
        assemble = build_workflow_assembler(
            llm,
            llm_with_tools,
            SELECTIVITY_SYSTEM + "\n\n--- Measurement report ---\n" + render_report(state),
        )
        response = await llm_with_tools.ainvoke(assemble(state))
        return {"messages": [response]}

    def after_intake(state: SelectivityState) -> Literal["conformers", "report"]:
        return "report" if state.get("blocked") else "conformers"

    def after_conformers(state: SelectivityState) -> Literal["paired_dock", "report"]:
        return "report" if state.get("blocked") else "paired_dock"

    def after_dock(state: SelectivityState) -> Literal["contacts", "report"]:
        return "report" if state.get("blocked") else "contacts"

    def should_continue(state: SelectivityState) -> Literal["tools", "__end__"]:
        messages = state["messages"]
        if not messages or not workflow_tools:
            return "__end__"
        last = messages[-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "__end__"

    async def refresh_node(
        state: SelectivityState, config: Optional[RunnableConfig] = None
    ) -> dict:
        from api.graph.state import refresh_state_from_backends

        return await refresh_state_from_backends(state, config)

    async def await_pending_ops_node(state: SelectivityState) -> dict:
        from api.graph.tools import drain_pending_ops

        unacked = await drain_pending_ops(timeout=10.0)
        if unacked:
            logger.warning(f"await_pending_ops: unacknowledged ops: {unacked}")
        return {}

    graph = StateGraph(SelectivityState)
    graph.add_node("intake", intake_node)
    graph.add_node("conformers", conformers_node)
    graph.add_node("paired_dock", paired_dock_node)
    graph.add_node("contacts", contacts_node)
    graph.add_node("record", record_node)
    graph.add_node("report", report_node)
    graph.add_node("await_pending_ops", await_pending_ops_node)
    graph.add_node("refresh_state", refresh_node)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", after_intake)
    graph.add_conditional_edges("conformers", after_conformers)
    graph.add_conditional_edges("paired_dock", after_dock)
    graph.add_edge("contacts", "record")
    graph.add_edge("record", "report")

    if workflow_tools:
        graph.add_node("tools", ToolNode(workflow_tools))
        graph.add_conditional_edges("report", should_continue)
        graph.add_edge("tools", "await_pending_ops")
        graph.add_edge("await_pending_ops", "refresh_state")
        graph.add_edge("refresh_state", "report")
    else:
        # No tool wrappers were handed in, so the closing turn has nothing to
        # call and the report is the end of it. Declaring the branch anyway
        # would name a node that does not exist.
        graph.add_edge("report", END)

    return graph.compile()
