# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The local screen belongs to the existing protein-design capability pack."""
from api.tools.binder_quality import ScreenBinderCandidatesTool
from api.tools.packs import select_active_tools, tools_for_invoked_tool


def test_screen_is_offline_eligible_and_not_bound_by_default():
    screen = ScreenBinderCandidatesTool()
    assert screen.runtime_meta.rl_eligible
    assert not screen.runtime_meta.requires_external_egress
    assert screen not in select_active_tools([screen])
    unlocked = tools_for_invoked_tool(screen.name)
    assert screen in select_active_tools([screen], extra_active_names=unlocked)


def test_explicit_and_natural_screening_requests_unlock_pack():
    from api.tools.packs import infer_intent_tools_from_text
    for text in ["screen_binder_candidates", "Screen existing binder candidates", "Evaluate binder candidates"]:
        assert "screen_binder_candidates" in infer_intent_tools_from_text(text)


def test_screen_references_have_contract_annotations():
    parameters = ScreenBinderCandidatesTool().get_schema()["function"]["parameters"]
    assert parameters["properties"]["target_sequence_ref"]["x-aevom-reference"] == {"data_type": "sequence"}
    candidate = parameters["properties"]["candidates"]["items"]["properties"]
    for key in ["binder_sequence_ref", "design_ref", "openfold3_ref", "boltz2_ref"]:
        assert "data_type" in candidate[key]["x-aevom-reference"]
    assert "x-aevom-reference" not in candidate["id"]
