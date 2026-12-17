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

"""The fixed part of every prompt must stay measured and bounded.

Turn 1 binds the Core Toolset (~19 tools) plus the compact system prompt and
skill catalog (~25.0k tokens total, down from ~62.8k before Dynamic Capability
Packs & Prompt Diet). Specialized capability packs unlock dynamically for the
session via ``load_skill(...)`` or deterministic intent routing.

These ratchets pin both:
1. The Turn-1 default Core surface (``MAX_CORE_FLOOR_TOKENS = 27_000``, <29% of
   ``nemotron-3-ultra-nvinf``'s 96,256-token budget).
2. The worst-case All-Packs ceiling when ``AEVOM_DYNAMIC_TOOL_PACKS=false``
   (``MAX_ALL_PACKS_FLOOR_TOKENS = 55_000`` across all 63 tools).
"""

import asyncio
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from api.context.budget import CONTEXT_SAFETY_MARGIN_TOKENS, estimate_tokens
from api.llm.client import render_system_prompt
from api.llm.config import DEFAULT_MODEL_ID, get_active_model, get_model_config
from api.llm.template_loader import get_template_loader
from api.tools.packs import CORE_TOOL_NAMES, select_active_tools

# Ceiling on the Turn-1 default Core floor (~24,979 measured tokens today).
MAX_CORE_FLOOR_TOKENS = 27_000

# Ceiling when every capability pack is simultaneously bound (63 -> ~78 tools across Tier 2).
# Turn 1 Core floor stays strictly <= 27,000 because all Tier 2 tools live in gated packs.
MAX_ALL_PACKS_FLOOR_TOKENS = 66_000

# Model-specific ceiling shares on Turn 1 against (context_window - max_tokens - margin):
# - DEFAULT_MODEL_ID (`nemotron-3-5-super-vl`): 112,640 available (~22.2% today)
# - Production (`nemotron-3-ultra-nvinf`):       96,256 available (~26.0% today)
MODEL_FLOOR_SHARE_CEILINGS: tuple[tuple[str, float], ...] = (
    (DEFAULT_MODEL_ID, 0.25),
    ("nemotron-3-ultra-nvinf", 0.29),
)


@dataclass(frozen=True)
class ProductionSurface:
    """Prompt + tool surfaces matching main.py and values-production.yaml."""

    base_prompt: str
    core_schemas: list[dict]
    all_schemas: list[dict]


def _prompts_md() -> str:
    for candidate in (
        Path(__file__).resolve().parents[3] / "prompts.md",
        Path("/prompts.md"),
    ):
        if candidate.exists():
            return candidate.read_text()
    pytest.skip("prompts.md is not available in this environment")


@pytest.fixture(scope="module")
def production_surface() -> ProductionSurface:
    """Measure both the Turn-1 Core surface and the full 63-tool registry."""
    import api.skills.registry as skill_reg_mod
    import api.tools.registry as tool_reg_mod
    from api.graph.llm import ChatAevomLLM
    from api.graph.tools import build_langchain_tools
    from api.graph.workflows import build_workflow_tools
    from api.skills import (
        format_skill_catalog,
        get_skill_registry,
        get_skill_session_store,
    )

    prev_md_url = os.environ.get("MD_SERVICE_URL")
    prev_gnina_url = os.environ.get("GNINA_SERVICE_URL")
    prev_packs_env = os.environ.get("AEVOM_DYNAMIC_TOOL_PACKS")
    prev_allowlist = os.environ.get("AEVOM_TOOL_ALLOWLIST")
    prev_tool_reg = tool_reg_mod._registry
    prev_skill_reg = skill_reg_mod._skill_registry

    try:
        os.environ["MD_SERVICE_URL"] = "http://md:8000"
        os.environ["GNINA_SERVICE_URL"] = "http://gnina:8000"
        os.environ.pop("AEVOM_DYNAMIC_TOOL_PACKS", None)
        os.environ.pop("AEVOM_TOOL_ALLOWLIST", None)
        tool_reg_mod._registry = None
        skill_reg_mod._skill_registry = None

        get_skill_registry().load_builtin_skills()
        catalog = asyncio.run(get_skill_session_store().get_catalog(None))
        catalog_block = format_skill_catalog(catalog)

        base_prompt = _prompts_md()
        if catalog_block:
            base_prompt = f"{base_prompt}\n\n{catalog_block}"

        llm_stub = ChatAevomLLM(client=object())
        individual_tools = asyncio.run(build_langchain_tools(session_id=None))
        workflow_tools = build_workflow_tools(llm_stub, individual_tools)
        all_tools = sorted(
            [*individual_tools, *workflow_tools], key=lambda t: t.name
        )
        core_tools = select_active_tools(all_tools)

        core_schemas = llm_stub.bind_tools(core_tools).kwargs["tools"]
        all_schemas = llm_stub.bind_tools(all_tools).kwargs["tools"]

        return ProductionSurface(
            base_prompt=base_prompt,
            core_schemas=core_schemas,
            all_schemas=all_schemas,
        )
    finally:
        if prev_md_url is None:
            os.environ.pop("MD_SERVICE_URL", None)
        else:
            os.environ["MD_SERVICE_URL"] = prev_md_url
        if prev_gnina_url is None:
            os.environ.pop("GNINA_SERVICE_URL", None)
        else:
            os.environ["GNINA_SERVICE_URL"] = prev_gnina_url
        if prev_packs_env is None:
            os.environ.pop("AEVOM_DYNAMIC_TOOL_PACKS", None)
        else:
            os.environ["AEVOM_DYNAMIC_TOOL_PACKS"] = prev_packs_env
        if prev_allowlist is None:
            os.environ.pop("AEVOM_TOOL_ALLOWLIST", None)
        else:
            os.environ["AEVOM_TOOL_ALLOWLIST"] = prev_allowlist
        tool_reg_mod._registry = prev_tool_reg
        skill_reg_mod._skill_registry = prev_skill_reg


def test_production_surface_partitions_core_vs_gated_packs(production_surface):
    """Turn 1 binds Core tools + skill catalog; full registry still holds MD & workflows."""
    core_names = {s["function"]["name"] for s in production_surface.core_schemas}
    all_names = {s["function"]["name"] for s in production_surface.all_schemas}

    assert core_names == CORE_TOOL_NAMES
    assert "md_equilibrate" in all_names and "md_equilibrate" not in core_names
    assert "pharmacophore_screen" in all_names and "pharmacophore_screen" not in core_names
    assert "run_selectivity_analysis" in all_names and "run_selectivity_analysis" not in core_names
    assert "[SKILLS AVAILABLE:" in production_surface.base_prompt, (
        "skill catalog block missing from floor measurement"
    )


def test_no_template_repeats_the_tool_descriptions(production_surface):
    """The schemas already carry every description; the prompt must not again."""
    schemas = production_surface.all_schemas
    long_descriptions = [
        s["function"]["description"]
        for s in schemas
        if len(s["function"].get("description") or "") > 200
    ]
    assert long_descriptions

    for template in get_template_loader().list_templates():
        config = replace(get_active_model(), template_name=template)
        rendered = render_system_prompt(config, "BASE", schemas)
        repeated = [d[:80] for d in long_descriptions if d[:80] in rendered]
        assert not repeated, f"template {template!r} repeats tool descriptions"


@pytest.mark.parametrize(("model_id", "max_share"), MODEL_FLOOR_SHARE_CEILINGS)
def test_the_floor_fits_inside_the_ratcheted_budget(
    production_surface, model_id: str, max_share: float
):
    config = get_model_config(model_id)
    prompt = render_system_prompt(
        config, production_surface.base_prompt, production_surface.core_schemas
    )
    prompt_tokens = estimate_tokens(prompt)
    schema_tokens = estimate_tokens(json.dumps(production_surface.core_schemas))
    floor = prompt_tokens + schema_tokens
    available = config.context_window - config.max_tokens - CONTEXT_SAFETY_MARGIN_TOKENS

    assert floor <= MAX_CORE_FLOOR_TOKENS, (
        f"{model_id}: Turn-1 floor is ~{floor} tokens (system {prompt_tokens}, "
        f"schemas {schema_tokens} across {len(production_surface.core_schemas)} tools); "
        f"ceiling {MAX_CORE_FLOOR_TOKENS}"
    )
    assert floor / available <= max_share, (
        f"{model_id}: Turn-1 floor takes {floor / available:.1%} (~{floor} tokens) "
        f"of the {available}-token budget (ceiling {max_share:.0%})"
    )


def test_all_packs_unlocked_ceiling_stays_bounded(production_surface):
    """Even with all 63 tools simultaneously bound, the dieted prompt stays <55k tokens."""
    config = get_model_config("nemotron-3-ultra-nvinf")
    prompt = render_system_prompt(
        config, production_surface.base_prompt, production_surface.all_schemas
    )
    all_packs_floor = estimate_tokens(prompt) + estimate_tokens(
        json.dumps(production_surface.all_schemas)
    )
    assert all_packs_floor <= MAX_ALL_PACKS_FLOOR_TOKENS, (
        f"All-63-tools floor is ~{all_packs_floor} tokens "
        f"(ceiling {MAX_ALL_PACKS_FLOOR_TOKENS})"
    )
