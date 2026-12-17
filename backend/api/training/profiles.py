# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declarative RL Training Profiles & Automatic Tool/Pack Discovery.

Replaces hardcoded training tool lists with a single registry-driven contract:
every new ``BaseTool`` registered in ``ToolRegistry`` automatically becomes
part of the RL environment when its backing service is configured and it is
eligible under the active :class:`TrainingProfile`.

Profiles:
- ``classic_5``: Legacy 5-tool set (``python_execute``, ``vina_dock``,
  ``molecule_info``, ``structure_query``, ``visualize_pdb``) for backward
  compatibility with ``pdb_v27`` baselines.
- ``offline_local``: Automatic discovery of ALL ``rl_eligible`` registered
  tools that require zero external internet egress (local + active in-cluster
  microservices such as RDKit, Vina, PyExec, Molstar, PLIP, ADMET, GNINA),
  paired with production's dynamic capability packs (``api.tools.packs``) and
  progressive skill disclosure (``load_skill`` / ``search_session_history``).
- ``cached_full``: Full production RL-eligible surface including external/NIM
  tools (for ``AEVOM_TOOL_CACHE_MODE=replay|mixed`` or live-key clusters).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from api.tools.packs import (
    GATED_PACK_TOOL_NAMES,
    infer_intent_tools_from_text,
    tools_for_invoked_tool,
    tools_for_skill,
)

logger = logging.getLogger(__name__)

TRAINING_PROFILE_ENV = "AEVOM_TRAINING_TOOL_PROFILE"
DEFAULT_TRAINING_PROFILE = "classic_5"

CLASSIC_5_TOOLS = (
    "python_execute",
    "vina_dock",
    "molecule_info",
    "structure_query",
    "visualize_pdb",
)

# Maps BaseTool.runtime_meta.requires_service -> env var declaring that service
_SERVICE_ENV_VARS: dict[str, str] = {
    "vina": "VINA_SERVICE_URL",
    "pyexec": "PYEXEC_SERVICE_URL",
    "rdkit": "RDKIT_SERVICE_URL",
    "molstar": "MOLSTAR_SERVICE_URL",
    "plip": "PLIP_SERVICE_URL",
    "admet": "ADMET_SERVICE_URL",
    "gnina": "GNINA_SERVICE_URL",
    "md": "MD_SERVICE_URL",
}

# Core local services assumed present whenever no explicit service env vars are
# configured (e.g., offline dataset generation or unit tests).
_DEFAULT_LOCAL_SERVICES = frozenset({"vina", "pyexec", "rdkit", "molstar"})


@dataclass(frozen=True)
class TrainingProfile:
    """Configuration governing which production tools enter an RL rollout."""

    name: str
    allow_external_egress: bool = False
    use_capability_packs: bool = True
    require_configured_services: bool = True
    explicit_allowlist: Optional[frozenset[str]] = None
    extra_denylist: frozenset[str] = frozenset()


TRAINING_PROFILES: dict[str, TrainingProfile] = {
    "classic_5": TrainingProfile(
        name="classic_5",
        allow_external_egress=False,
        use_capability_packs=False,
        require_configured_services=False,
        explicit_allowlist=frozenset(CLASSIC_5_TOOLS),
    ),
    "offline_local": TrainingProfile(
        name="offline_local",
        allow_external_egress=False,
        use_capability_packs=True,
        require_configured_services=True,
    ),
    "cached_full": TrainingProfile(
        name="cached_full",
        allow_external_egress=True,
        use_capability_packs=True,
        require_configured_services=True,
    ),
}


def get_training_profile(name: Optional[str] = None) -> TrainingProfile:
    """Resolve active ``TrainingProfile`` from explicit name or env var."""
    chosen = (
        (name or os.environ.get(TRAINING_PROFILE_ENV, DEFAULT_TRAINING_PROFILE))
        .strip()
        .lower()
    )
    if chosen not in TRAINING_PROFILES:
        logger.warning(
            "[training.profiles] Unknown profile %r; falling back to %r",
            chosen,
            DEFAULT_TRAINING_PROFILE,
        )
        chosen = DEFAULT_TRAINING_PROFILE
    return TRAINING_PROFILES[chosen]


def active_training_services() -> frozenset[str]:
    """Return service names configured via ``*_SERVICE_URL`` env vars.

    If none of the core service URLs are set (unit tests / offline adapter),
    defaults to the standard core set (``vina``, ``pyexec``, ``rdkit``, ``molstar``).
    """
    configured = {
        svc
        for svc, env_var in _SERVICE_ENV_VARS.items()
        if os.environ.get(env_var, "").strip()
    }
    if not configured:
        return _DEFAULT_LOCAL_SERVICES
    return frozenset(configured)


def _strip_extensions(obj: Any) -> Any:
    """Recursively strip Aevom ``x-*`` JSON schema extensions for Responses API."""
    if isinstance(obj, dict):
        return {
            k: _strip_extensions(v)
            for k, v in obj.items()
            if not str(k).startswith("x-")
        }
    if isinstance(obj, list):
        return [_strip_extensions(item) for item in obj]
    return obj


def openai_chat_schema_to_responses_tool(
    raw_schema: dict[str, Any],
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Convert an OpenAI Chat Completions tool schema to Responses API format."""
    func = raw_schema.get("function", raw_schema)
    params = _strip_extensions(func.get("parameters", {}) or {})
    clean_params = {
        "type": params.get("type", "object"),
        "properties": params.get("properties", {}),
        "required": params.get("required", []),
        "additionalProperties": False,
    }
    out: dict[str, Any] = {
        "type": "function",
        "name": func["name"],
        "description": func.get("description", ""),
        "parameters": clean_params,
    }
    if strict:
        out["strict"] = True
    return out


def resolve_rl_tool_schemas(
    profile_name: Optional[str] = None,
    *,
    registry: Optional[Any] = None,
    available_services: Optional[Iterable[str]] = None,
) -> list[dict[str, Any]]:
    """Dynamically build Responses API tool schemas from ``ToolRegistry``.

    Because eligibility comes from ``tool.runtime_meta`` on every registered
    ``BaseTool``, adding a new production tool to ``_register_default_tools``
    automatically includes it under ``offline_local`` / ``cached_full`` with
    zero training-code edits.
    """
    from api.tools.registry import get_registry

    profile = get_training_profile(profile_name)
    reg = registry if registry is not None else get_registry()
    svc_set = (
        frozenset(available_services)
        if available_services is not None
        else active_training_services()
    )

    schemas: list[dict[str, Any]] = []
    # Preserve deterministic alphabetical order for prefix-cache stability
    # (except classic_5 which preserves its historical test ordering).
    ordered_names = (
        list(CLASSIC_5_TOOLS)
        if profile.name == "classic_5"
        else sorted(reg.tool_names)
    )
    for tname in ordered_names:
        tool = reg.get(tname)
        if tool is None:
            continue
        if tname in profile.extra_denylist:
            continue
        if profile.explicit_allowlist is not None:
            if tname not in profile.explicit_allowlist:
                continue
        else:
            meta = tool.runtime_meta
            if not meta.rl_eligible or meta.browser_only:
                continue
            if meta.requires_external_egress and not profile.allow_external_egress:
                continue
            if (
                profile.require_configured_services
                and meta.requires_service
                and meta.requires_service not in svc_set
            ):
                continue

        schemas.append(
            openai_chat_schema_to_responses_tool(
                tool.get_schema(),
                strict=(profile.name == "classic_5"),
            )
        )
    return schemas


def select_rl_active_tools(
    all_schemas: list[dict[str, Any]],
    input_items: list[Any],
    *,
    state: Optional[dict[str, Any]] = None,
    unlocked_tools: Optional[Iterable[str]] = None,
    profile_name: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Apply production's Dynamic Capability Packs to a Responses API rollout turn.

    Under ``classic_5`` (or when capability packs are disabled), returns
    ``all_schemas`` unchanged. Under ``offline_local`` / ``cached_full``,
    starts on production's Core Toolset and dynamically unlocks domain packs
    from user intent, state signals (``candidates``/``selections``), prior
    ``load_skill(skill_id=...)`` calls, or direct pack tool invocations.
    """
    profile = get_training_profile(profile_name)
    if not profile.use_capability_packs:
        return list(all_schemas)

    unlocked: set[str] = set(unlocked_tools or ())
    if state:
        if state.get("candidates"):
            unlocked.update(tools_for_skill("lead-optimization"))
        if state.get("selections"):
            unlocked.update({"select_residues", "combine_selections", "show_selection"})

    for item in input_items or ():
        itype = item.get("type") if isinstance(item, dict) else getattr(item, "type", "")
        role = item.get("role") if isinstance(item, dict) else getattr(item, "role", "")
        if role == "user":
            content = (
                item.get("content")
                if isinstance(item, dict)
                else getattr(item, "content", "")
            )
            if isinstance(content, str):
                unlocked.update(infer_intent_tools_from_text(content))
        elif itype == "function_call":
            fname = item.get("name") if isinstance(item, dict) else getattr(item, "name", "")
            if fname == "load_skill":
                raw_args = (
                    item.get("arguments")
                    if isinstance(item, dict)
                    else getattr(item, "arguments", "")
                )
                try:
                    import json

                    args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    args = {}
                sid = args.get("skill_id", "") if isinstance(args, dict) else ""
                if sid:
                    unlocked.update(tools_for_skill(str(sid)))
            elif fname in GATED_PACK_TOOL_NAMES:
                unlocked.update(tools_for_invoked_tool(str(fname)))

    selected = [
        s
        for s in all_schemas
        if s.get("name", "") not in GATED_PACK_TOOL_NAMES
        or s.get("name", "") in unlocked
    ]
    return sorted(selected, key=lambda s: str(s.get("name", "")))
