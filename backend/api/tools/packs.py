# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core toolset and session-sticky Domain Capability Packs.

Binding all 63 builtin + workflow tool schemas on Turn 1 consumed ~44.9k tokens
before any conversation history. This module partitions Aevom's builtin tool
surface into:

1. ``CORE_TOOL_NAMES`` (~19 tools): always bound on every turn for structure
   and small-molecule lookup, Python/RDKit execution, MolQL selection, Vina
   docking, Boltz-2 folding/affinity, PLIP interactions, 3D visualization,
   session-history search, browser download, and progressive skill disclosure.
2. ``CAPABILITY_PACKS``: domain-specific tool bundles unlocked dynamically for
   the session when:
   - the model calls ``load_skill(skill_id=...)`` for an associated skill,
   - lightweight deterministic intent patterns match a user message,
   - session state already carries domain artifacts (e.g. ``job_notices`` for
     MD or ``candidates`` for lead optimization), or
   - a tool in the pack is invoked directly.

Dynamic MCP tools, self-hosted NIM tools, user-installed SkillContract tools,
and synthetic test tools are never in ``GATED_PACK_TOOL_NAMES``, so they remain
bound whenever present.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

DYNAMIC_TOOL_PACKS_ENV = "AEVOM_DYNAMIC_TOOL_PACKS"
BIND_WORKFLOWS_BY_DEFAULT_ENV = "AEVOM_BIND_WORKFLOWS_BY_DEFAULT"


def dynamic_tool_packs_enabled() -> bool:
    """Whether capability-pack gating is active (default True).

    Disabled when ``AEVOM_DYNAMIC_TOOL_PACKS=false`` or when an explicit
    ``AEVOM_TOOL_ALLOWLIST`` narrows the deployment's tool surface for an
    external benchmark harness.
    """
    raw = os.environ.get(DYNAMIC_TOOL_PACKS_ENV, "true").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if os.environ.get("AEVOM_TOOL_ALLOWLIST", "").strip():
        return False
    return True


def bind_workflows_by_default() -> bool:
    """Whether the 4 prose workflow subgraphs bind on Turn 1 without intent cues."""
    raw = os.environ.get(BIND_WORKFLOWS_BY_DEFAULT_ENV, "false").strip().lower()
    return raw in ("1", "true", "yes", "on")


# Always-bound Core Toolset (~19 tools).
CORE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        # Structure & sequence retrieval
        "search_rcsb",
        "fetch_and_clean_pdb",
        "fetch_protein_sequence",
        # Small molecule lookup & properties
        "search_pubchem",
        "get_pubchem_properties",
        "download_pubchem_sdf",
        "molecule_info",
        "chembl_search",
        # 3D viewer & MolQL selection
        "visualize_pdb",
        "visualize_sdf",
        "structure_query",
        "get_viewer_state",
        # Core compute, docking, co-folding, & interactions
        "python_execute",
        "vina_dock",
        "boltz2",
        "plip_interactions",
        # Progressive skill disclosure, memory, & artifact delivery
        "load_skill",
        "load_skill_resource",
        "search_session_history",
        "download_to_browser",
    }
)


@dataclass(frozen=True)
class CapabilityPack:
    """A domain bundle of specialized builtin/workflow tools."""

    id: str
    description: str
    tool_names: frozenset[str]
    skill_ids: frozenset[str] = field(default_factory=frozenset)
    intent_patterns: tuple[re.Pattern[str], ...] = field(default_factory=tuple)


def _compile(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


CAPABILITY_PACKS: tuple[CapabilityPack, ...] = (
    CapabilityPack(
        id="chemical-space-and-similarity",
        description="3D Shape + Electrostatic Potential similarity (ESP-Sim) bioisostere scoring, federated PubChem/ZINC20/ZINC22 open catalog search, and self-hosted FPSim2/SubstructLibrary/USRCAT chemical space search.",
        tool_names=frozenset(
            {
                "espsim_score",
                "search_zinc_pubchem",
                "search_local_chemspace",
                "synthon_screen",
                "job_status",
                "job_cancel",
                "molecule_gates",
            }
        ),
        skill_ids=frozenset({"open-chemical-space", "vsynths-synthon-screening"}),
        intent_patterns=_compile(
            r"\bespsim(?:_score)?\b|\belectrostatic\s+(?:potential\s+)?similarity\b",
            r"\bbioisoster(?:e|ic|ism)\b|\bshape[\s-]+(?:and[\s-]+)?(?:esp|electrostatic)\b",
            r"\bsearch_(?:zinc_pubchem|local_chemspace)\b",
            r"\bsynthon_screen\b|\bv[\s-]?synthes\b|\bsynthon\s+screen(?:ing)?\b|\bminimal\s+enumeration\b",
            r"\bhierarchical\s+(?:synthon|virtual)\s+screen|\bcombinatorial\s+(?:screen|enumerat)",
            r"\bsynthons?\b.*\b(?:screen|pocket|dock|enumerat)",
            r"\bzinc(?:20|22)\b|\bcartblanche22?\b|\bsmallworld\b|\barthor\b",
            r"\bfpsim2\b|\busrcat\b|\bsubstruct(?:ure)?\s+(?:search|library)\b",
            r"\bpurchasable\s+(?:analogs?|analogues?|compounds?|catalog)\b",
            r"\bopen\s+chemical\s+space\b",
        ),
    ),
    CapabilityPack(
        id="crystallography-and-selectivity",
        description="Experimental X-ray electron-density validation (MTZ/CCP4 RSCC, B-factors, altlocs), 3D volumetric Mol* density/GIST visualization, and aligned paralog pocket comparison.",
        tool_names=frozenset(
            {
                "validate_density",
                "visualize_density",
                "compare_paralog_pockets",
                "ensemble_dock",
                "job_status",
                "job_cancel",
                "conserved_waters",
                "crystal_waters",
            }
        ),
        skill_ids=frozenset({"electron-density-validation", "gist-water-thermodynamics"}),
        intent_patterns=_compile(
            r"\b(?:validate|visualize)_density\b",
            r"\bcompare_paralog_pockets\b",
            r"\b(?:mtz|ccp4|mrc)\b",
            r"\b(?:2m?fo[\s-]*dfc|m?fo[\s-]*dfc|electron\s+density|rscc|rsr)\b",
            r"\b(?:b[\s-]*factor|altloc|unmodeled\s+(?:density|blob))\b",
            r"\bparalog(?:s|\s+pocket|\s+selectivity)?\b",
            r"\bdifferential\s+gist\b|\bddg\s+map\b",
        ),
    ),
    CapabilityPack(
        id="molecular-dynamics",
        description="OpenMM equilibration/production MD, background job controls, and conserved/crystal waters.",
        tool_names=frozenset(
            {
                "md_equilibrate",
                "md_simulate",
                "md_get_defaults",
                "md_gist",
                "md_gist_compare",
                "md_interactions",
                "visualize_density",
                "job_status",
                "job_cancel",
                "prepare_crystal_ligand",
                "conserved_waters",
                "crystal_waters",
                "prepare_receptor",
            }
        ),
        skill_ids=frozenset({"molecular-dynamics", "gist-water-thermodynamics"}),
        intent_patterns=_compile(
            r"\bmolecular\s+dynamics\b",
            r"\b(?:run|start|perform)\s+md\b",
            r"\bmd_(?:equilibrate|simulate|get_defaults|gist|gist_compare|interactions)\b",
            r"\bgist\b",
            r"\bprolif\b|\bwater[\s-]+bridges?\b",
            r"\bunhappy\s+waters?\b|\bwater\s+thermodynamics\b",
            r"\bpropka\b",
            r"\bopenmm\b",
            r"\bequilibrat(?:e|ion)\b",
            r"\bsolvat(?:e|ion)\b",
            r"\bexplicit\s+solvent\b",
            r"\bimplicit\s+solvent\b",
            r"\btrajector(?:y|ies)\b",
            r"\b(?:conserved|bridging|structural|crystal)\s+waters?\b",
            r"\bhydration\s+(?:site|map)s?\b",
            r"\bjob[_\s](?:status|cancel)\b",
            r"\bprepare_crystal_ligand\b",
            r"\bprepare_receptor\b",
        ),
    ),
    CapabilityPack(
        id="protein-design",
        description="RFDiffusion backbone design, ProteinMPNN inverse folding, MSA search, OpenFold3, and residue design specs.",
        tool_names=frozenset(
            {
                "rfdiffusion_design_backbone",
                "screen_binder_candidates",
                "proteinmpnn_design_sequence",
                "msa_search",
                "openfold3",
                "lookup_ccd_code",
                "convert_structure",
                "create_design_spec",
                "validate_design_spec",
                "select_residues",
                "combine_selections",
                "show_selection",
            }
        ),
        skill_ids=frozenset(
            {
                "rfdiffusion-nim",
                "proteinmpnn-nim",
                "msa-search-nim",
                "boltz2-nim",
                "structure-selection-analysis",
            }
        ),
        intent_patterns=_compile(
            r"\brfdiffusion\b",
            r"\bproteinmpnn\b",
            r"\binverse[\s-]+fold(?:ing)?\b",
            r"\b(?:protein|peptide)\s+binder\b",
            r"\bdesign\s+(?:a\s+)?(?:small\s+)?(?:protein|binder|backbone|sequence|motif)\b",
            r"\b(?:generate|build)\s+(?:a\s+)?backbone\b",
            r"\bcandidate\s+sequences?\b",
            r"\bde\s+novo\s+(?:protein|backbone|binder|design|sequence)\b",
            r"\bmotif\s+scaffold(?:ing)?\b",
            r"\bhotspot(?:_res|\s+residues?)?\b",
            r"\bepitope\b",
            r"\bdesign[\s_]spec\b",
            r"\bmsa(?:_search)?\b",
            r"\bmultiple\s+sequence\s+alignment\b",
            r"\bhomologous\s+sequences\b",
            r"\bopenfold3?\b",
            r"\bscreen_binder_candidates\b",
            r"\b(?:screen|screening|evaluate|assess)\s+(?:existing\s+)?binder(?:\s+candidates?)?\b",
            r"\bccd\s+code\b",
            r"\bconvert_structure\b",
            r"\bselect_residues\b",
            r"\bcombine_selections\b",
        ),
    ),
    CapabilityPack(
        id="generative-chemistry",
        description="GenMol SAFE molecule generation, drug-likeness gates, and ADMET developability profiling.",
        tool_names=frozenset(
            {
                "genmol_generate_molecules",
                "smiles_to_safe",
                "safe_to_smiles",
                "molecule_gates",
                "admet_predict",
                "convert_structure",
            }
        ),
        skill_ids=frozenset({"genmol-nim", "rdkit"}),
        intent_patterns=_compile(
            r"\bgenmol\b",
            r"\bsafe[\s_-](?:notation|string|mask|to_smiles)\b",
            r"\bsmiles_to_safe\b",
            r"\bscaffold\s+decorat(?:e|ion)\b",
            r"\b(?:generate|invent)\s+(?:de\s+novo\s+)?(?:molecules?|analogs?|analogues?|compounds?)\b",
            r"\badmet(?:_predict)?\b",
            r"\bherg\b",
            r"\bblood[\s-]+brain\s+barrier\b|\bbbb\b",
            r"\bcyp(?:3a4|2d6|2c9|2c19|1a2)\b",
            r"\bames\s+mutagenicity\b|\bhepatocyte\s+clearance\b|\bcaco[\s-]?2\b",
            r"\btoxicity\b|\bdevelopability\b",
            r"\bmolecule_gates\b",
            r"\bdrug[\s-]+like(?:ness)?\b|\blipinski\b|\bpains\b|\bbrenk\b|\bsynthesizab",
        ),
    ),
    CapabilityPack(
        id="fragment-and-scaffold",
        description="Pose-preserving fragment linking/growth, exit vectors, ligand carving, and scaffold hopping.",
        tool_names=frozenset(
            {
                "fragment_exit_vectors",
                "fragment_link",
                "carve_ligand",
                "align_to_reference",
                "probe_grid",
                "genmol_generate_molecules",
                "smiles_to_safe",
                "molecule_gates",
            }
        ),
        skill_ids=frozenset({"fragment-assembly", "scaffold-hopping"}),
        intent_patterns=_compile(
            r"\bfragment_(?:link|exit_vectors)\b",
            r"\b(?:link|join|connect|merge|grow)\s+(?:these\s+|the\s+|two\s+|posed\s+)?fragments?\b",
            r"\bfragment[\s-]+(?:linking|growing|growth|assembly|merging)\b",
            r"\bexit[\s-]+vectors?\b",
            r"\bscaffold[\s-]+hop(?:ping)?\b",
            r"\bnew\s+chemotype\b",
            r"\bcarve_ligand\b",
            r"\balign_to_reference\b",
            r"\bprobe_grid\b",
            r"\bsimilarity[\s_]+(?:ceiling|max)\b|\bscaffold_mcs_ratio_max\b",
        ),
    ),
    CapabilityPack(
        id="lead-optimization",
        description="Multi-parameter lead optimization, tolerance checking, labeled SAR ranking, candidate ledger, and artifact submission.",
        tool_names=frozenset(
            {
                "molecule_gates",
                "admet_predict",
                "query_candidates",
                "best_candidate",
                "record_candidates",
                "rank_by_labeled_actives",
                "train_sar_model",
                "predict_sar_model",
                "mmp_analyze",
                "rgroup_decompose",
                "select_diverse_compounds",
                "submit_artifact",
            }
        ),
        skill_ids=frozenset({"lead-optimization", "sar-and-mmp"}),
        intent_patterns=_compile(
            r"\b(?:optimiz|optimis)(?:e|ing|ation)\b.*\b(?:molecule|lead|compound|analog|analogue|propert|potency|affinity|solubility|clearance)\b",
            r"\blead\s+optimi[sz]ation\b",
            r"\b(?:increase|decrease|change)\s+tolerance\b",
            r"\bhold(?:ing)?\s+(?:other\s+)?properties\b",
            r"\b(?:query|best|record)_candidates?\b|\bcandidate\s+ledger\b",
            r"\brank_by_labeled_actives\b",
            r"\b(?:train|predict)_sar_model\b|\bchemprop\b|\bxgboost\b|\bscaffold[\s-]+cv\b|\bqsar\b|\bmpnn\b",
            r"\bepistemic(?:\s+uncertainty)?\b|\bapplicability\s+domain\b",
            r"\b(?:mmp_analyze|mmpa?\b|matched\s+molecular\s+pairs?|activity\s+cliffs?)\b",
            r"\b(?:rgroup_decompose|r[\s-]?group\s+(?:decomp(?:os(?:e|ition))?|table|matrix))\b",
            r"\b(?:select_diverse_compounds|maxmin|butina|shoichet|colloidal\s+aggregat(?:or|ion)s?)\b",
            r"\bdivers(?:e|ity)\s+(?:subset|compounds?|selection|pick(?:ing)?)\b",
            r"\blabel(?:ed|led)\s+(?:set|actives?|compounds?|sar)\b",
            r"\b(?:sar|structure[\s-]+activity)\b",
            r"\benrich(?:es|ment)?\s+for\s+actives?\b|\broc[\s_-]?auc\b|\bbedroc\b",
            r"\bsubmit_artifact\b",
            r"\bsimilarity\s+floor\b|\bsimilarity_min\b",
        ),
    ),
    CapabilityPack(
        id="pharmacophore-and-screening",
        description="3D pharmacophore modeling/screening, batch library docking, DEL informatics (linker curation, BRICS synthon enrichment, PU-bagged ML), labeled SAR ranking, active/inactive classification, and target selectivity.",
        tool_names=frozenset(
            {
                "dock_library",
                "gnina_rescore",
                "gnina_dock",
                "pose_validate",
                "ensemble_dock",
                "job_status",
                "job_cancel",
                "pharmacophore_model",
                "pharmacophore_compare",
                "pharmacophore_screen",
                "visualize_pharmacophore",
                "probe_grid",
                "rank_by_labeled_actives",
                "del_curate",
                "del_analyze",
                "submit_artifact",
                "run_selectivity_analysis",
            }
        ),
        skill_ids=frozenset(
            {
                "pharmacophore-modeling",
                "active-inactive-classification",
                "del-informatics",
                "gnina-rescoring",
            }
        ),
        intent_patterns=_compile(
            r"\bpharmacophore\b",
            r"\bdock_library\b",
            r"\bgnina(?:_rescore|_dock)?\b",
            r"\b(?:posebusters|pose_validate|validate[_\s]+poses?|steric[_\s]+clash)\b",
            r"\bcnn[_\s]?(?:score|affinity|vs|variance|rescor)\b",
            r"\bensemble[_\s]?dock(?:ing)?\b",
            r"\baltloc(?:s)?\b",
            r"\brescor(?:e|ing)\b",
            r"\bdel_(?:curate|analyze)\b",
            r"\b(?:dna[\s-]+encoded|off[\s-]+dna|synthon|disynthon|monosynthon|pu[\s-]+bagg)\b",
            r"\bvirtual\s+screen(?:ing)?\b|\bscreen\s+(?:a\s+|this\s+)?library\b",
            r"\bdock(?:ing)?\s+(?:at\s+least\s+|up\s+to\s+|all\s+|the\s+|this\s+|these\s+|top\s+)?(?:\d+\s+)?(?:compounds?|molecules?|ligands?|hits?|analogs?|analogues?|series|set|library|batch|csv)\b",
            r"\b(?:del|dna[\s-]+encoded|compound|chemical|screening)\s+library\b",
            r"\bcorrelat(?:e|ing|ion)\b.*\b(?:ic50|pic50|ki|kd|ec50|potenc|activit)",
            r"\b(?:ic50|pic50|ki|kd|ec50)\b.*\bcorrelat(?:e|ing|ion)\b",
            r"\breproduc(?:e|ing)\s+(?:the\s+)?activity\s+trend\b",
            r"\bactives?\s+(?:and|from|vs\.?|versus)\s+inactives?\b",
            r"\bhits?\s+and\s+decoys?\b",
            r"\bselectiv(?:e|ity)\b|\bparalog\b|\boff[\s-]+target\b|\bcounter[\s-]+target\b",
            r"\brun_selectivity_analysis\b",
            r"\brank_by_labeled_actives\b",
        ),
    ),
    CapabilityPack(
        id="workflow-subgraphs",
        description="Optional multi-step LangGraph workflow subgraphs.",
        tool_names=frozenset(
            {
                "run_small_molecule_analysis",
                "run_structure_prediction",
                "run_docking_workflow",
                "run_protein_ligand_analysis",
            }
        ),
        skill_ids=frozenset(),
        intent_patterns=_compile(
            r"\brun_(?:small_molecule_analysis|structure_prediction|docking_workflow|protein_ligand_analysis)\b",
        ),
    ),
)

PACKS_BY_ID: dict[str, CapabilityPack] = {pack.id: pack for pack in CAPABILITY_PACKS}

# Every tool controlled by a capability pack (and not in CORE_TOOL_NAMES).
# Any tool NOT in this set (Core tools, MCP tools, self-hosted NIM tools,
# SkillContract tools, synthetic test tools, http_request) stays bound.
GATED_PACK_TOOL_NAMES: frozenset[str] = (
    frozenset().union(*(pack.tool_names for pack in CAPABILITY_PACKS))
    - CORE_TOOL_NAMES
)

ALL_PACK_COVERED_TOOL_NAMES: frozenset[str] = CORE_TOOL_NAMES | GATED_PACK_TOOL_NAMES


def tools_for_skill(
    skill_id: str,
    *,
    allowed_tools: Optional[Iterable[str]] = None,
    announced_tools: Optional[Iterable[str]] = None,
) -> set[str]:
    """Return all gated/pack tool names unlocked when ``skill_id`` is loaded."""
    unlocked: set[str] = set()
    sid = (skill_id or "").strip()
    for pack in CAPABILITY_PACKS:
        if sid in pack.skill_ids:
            unlocked.update(pack.tool_names)
    if allowed_tools:
        unlocked.update(t for t in allowed_tools if t)
    if announced_tools:
        unlocked.update(t for t in announced_tools if t)
    return unlocked


def tools_for_invoked_tool(tool_name: str) -> set[str]:
    """Return sibling pack tools when a gated tool is invoked directly."""
    unlocked: set[str] = set()
    for pack in CAPABILITY_PACKS:
        if tool_name in pack.tool_names:
            unlocked.update(pack.tool_names)
    return unlocked


def infer_intent_tools_from_text(text: str) -> set[str]:
    """Zero-LLM deterministic pack pre-activation from user prompt text."""
    if not text:
        return set()
    unlocked: set[str] = set()
    for pack in CAPABILITY_PACKS:
        if any(pat.search(text) for pat in pack.intent_patterns):
            unlocked.update(pack.tool_names)
    if bind_workflows_by_default():
        unlocked.update(PACKS_BY_ID["workflow-subgraphs"].tool_names)
    return unlocked


def infer_tools_from_state(state: Optional[dict[str, Any]]) -> set[str]:
    """Infer tools that should be active from conversation messages & state signals."""
    unlocked: set[str] = set()
    if bind_workflows_by_default():
        unlocked.update(PACKS_BY_ID["workflow-subgraphs"].tool_names)
    if not state:
        return unlocked

    # State-driven signals:
    # 1. Background jobs finished/present -> ensure job_status/job_cancel and
    #    the pack matching each job's job_type are bound.
    job_notices = state.get("job_notices") or ()
    if job_notices:
        unlocked.update({"job_status", "job_cancel"})
        for notice in job_notices:
            jtype = (
                (notice.get("job_type") or "")
                if isinstance(notice, dict)
                else ""
            )
            if jtype in ("DockLib", "GninaRescore", "EnsembleDock"):
                unlocked.update(PACKS_BY_ID["pharmacophore-and-screening"].tool_names)
            elif jtype == "SynthonScreen":
                unlocked.update(PACKS_BY_ID["chemical-space-and-similarity"].tool_names)
            elif jtype in ("MDeq", "MDsm", ""):
                unlocked.update(PACKS_BY_ID["molecular-dynamics"].tool_names)
    # 2. Candidate ledger populated -> ensure candidate ledger & gate tools are bound
    if state.get("candidates"):
        unlocked.update(PACKS_BY_ID["lead-optimization"].tool_names)
    # 3. Active selections present -> ensure selection manipulation tools are bound
    if state.get("selections"):
        unlocked.update(
            {"select_residues", "combine_selections", "show_selection"}
        )

    # Carry forward any tools explicitly recorded in state["active_tools"]
    for name in state.get("active_tools") or ():
        if name:
            unlocked.add(str(name))

    # Inspect user messages in state["messages"] for deterministic intent cues
    # and prior AIMessage tool_calls so resumed turns retain unlocked packs.
    for msg in state.get("messages") or ():
        role = getattr(msg, "type", None) or (
            msg.get("role") if isinstance(msg, dict) else None
        )
        content = (
            msg.get("content", "")
            if isinstance(msg, dict)
            else getattr(msg, "content", "")
        )
        # Skip injected trailing state envelopes (marked with aevom_envelope)
        extra_kw = (
            msg.get("additional_kwargs")
            if isinstance(msg, dict)
            else getattr(msg, "additional_kwargs", None)
        ) or {}
        if extra_kw.get("aevom_envelope"):
            continue

        if role in ("human", "user") and isinstance(content, str):
            unlocked.update(infer_intent_tools_from_text(content))
        elif role in ("ai", "assistant"):
            tcs = (
                msg.get("tool_calls")
                if isinstance(msg, dict)
                else getattr(msg, "tool_calls", None)
            ) or ()
            for tc in tcs:
                tc_name = (
                    tc.get("name", "")
                    if isinstance(tc, dict)
                    else getattr(tc, "name", "")
                )
                if tc_name == "load_skill":
                    args = (
                        tc.get("args", {})
                        if isinstance(tc, dict)
                        else getattr(tc, "args", {})
                    ) or {}
                    sid = args.get("skill_id", "") if isinstance(args, dict) else ""
                    if sid:
                        unlocked.update(tools_for_skill(str(sid)))
                elif tc_name in GATED_PACK_TOOL_NAMES:
                    unlocked.update(tools_for_invoked_tool(tc_name))

    return unlocked


def select_active_tools(
    all_tools: list[Any],
    state: Optional[dict[str, Any]] = None,
    extra_active_names: Optional[Iterable[str]] = None,
) -> list[Any]:
    """Filter ``all_tools`` to Core + unlocked capability packs (sorted by name).

    Preserves deterministic alphabetical ordering so LLM provider prefix caches
    stay stable across iterations whenever the active tool set has not changed.
    """
    if not dynamic_tool_packs_enabled():
        return sorted(all_tools, key=lambda t: getattr(t, "name", ""))

    unlocked = infer_tools_from_state(state)
    if extra_active_names:
        unlocked.update(extra_active_names)

    selected = [
        tool
        for tool in all_tools
        if getattr(tool, "name", "") not in GATED_PACK_TOOL_NAMES
        or getattr(tool, "name", "") in unlocked
    ]
    return sorted(selected, key=lambda t: getattr(t, "name", ""))
