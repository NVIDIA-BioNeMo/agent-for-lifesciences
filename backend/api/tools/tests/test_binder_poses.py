# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native screen regression tests: identity, actual provenance, and fixed geometry gates."""
import io
import json

import numpy as np
import pytest
from Bio.PDB import MMCIFIO, PDBParser
from Bio.SeqUtils import seq3

from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.tools.base import ContentType, _session_id_ctx, _storage_ctx
from api.tools.binder_quality import ScreenBinderCandidatesTool, _fit, _rms, _score_table
from api.tools.registry import ToolRegistry

TARGET = "ACDE"
BINDER = "FGHI"  # Equal lengths deliberately prevent length-based role inference.
TARGET_CA = np.array([[0., 0., 0.], [3., 0., 0.], [1., 2., 0.], [1., 1., 3.]])
BINDER_CA = TARGET_CA + np.array([0., 0., 8.])


def structure(target=TARGET, binder=BINDER, target_ca=None, binder_ca=None, swapped=False, cif=False):
    coordinates = [("T", target, TARGET_CA if target_ca is None else target_ca),
                   ("B", binder, BINDER_CA if binder_ca is None else binder_ca)]
    lines, serial = [], 1
    for chain, sequence, coords in coordinates[::-1] if swapped else coordinates:
        for i, (aa, xyz) in enumerate(zip(sequence, coords), 1):
            x, y, z = xyz
            lines.append(f"ATOM  {serial:5d}  CA  {seq3(aa).upper()} {chain}{i:4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{80.:6.2f}           C  ")
            serial += 1
        lines.append("TER")
    pdb = "\n".join(lines) + "\nEND\n"
    if not cif:
        return pdb
    writer = MMCIFIO()
    writer.set_structure(PDBParser(QUIET=True).get_structure("test", io.StringIO(pdb)))
    output = io.StringIO()
    writer.save(output)
    return output.getvalue()


@pytest.fixture(autouse=True)
def isolated_context():
    tokens = (_storage_ctx.set(None), _session_id_ctx.set(None))
    yield
    _session_id_ctx.reset(tokens[1])
    _storage_ctx.reset(tokens[0])


@pytest.fixture
def setup():
    storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    registry = ToolRegistry()
    registry.register(ScreenBinderCandidatesTool())
    return registry, storage


async def inputs(setup, *, of3=.8, boltz=.95, of3_source="openfold3", of3_content=None,
                 boltz_content=None, design_content=None, binder=BINDER, target_session="current"):
    _, storage = setup
    async def store(kind, content, **metadata):
        return await storage.store(kind, content.encode(), {"session_id": "current", **metadata})
    target = await store("sequence", TARGET, session_id=target_session)
    binder_ref = await store("sequence", binder, source="user_upload")
    design = await store("annotated_cif", design_content or structure(cif=True), source="user_upload")
    of3_ref = await store("pdb", of3_content or structure(swapped=True), source=of3_source, iptm_score=of3)
    boltz_ref = await store("mmcif", boltz_content or structure(cif=True), source="boltz2", confidence_score=boltz)
    return {"target_sequence_ref": target, "candidates": [{"id": "new_design", "binder_sequence_ref": binder_ref,
            "design_ref": design, "openfold3_ref": of3_ref, "boltz2_ref": boltz_ref}]}


async def screen(setup, args):
    registry, storage = setup
    result = await registry.execute("screen_binder_candidates", args, SessionScopedStorage(storage, "current"), session_id="current")
    assert result.content_type == ContentType.JSON, result.data
    report = json.loads(await storage.retrieve(result.data["report_ref"]))
    json.dumps(report, allow_nan=False)
    return report, result.data


@pytest.mark.asyncio
async def test_swapped_equal_length_chains_and_stored_report(setup):
    args = await inputs(setup)
    args["hotspot_indices"] = [1, 4]
    report, summary = await screen(setup, args)
    row = report["candidates"][0]
    assert row["status"] == "pass" and row["sequence_match"]
    assert row["models"]["of3"]["target_chain"] == "T"
    assert row["models"]["of3"]["binder_chain"] == "B"
    assert len(row["comparisons"]) == 3
    assert row["composition"]["counts"] == {"F": 1, "G": 1, "H": 1, "I": 1}
    assert summary["counts"] == {"pass": 1}
    assert set(summary["candidates"][0]["pose_rmsd_A"]) == set(row["comparisons"])
    _, metadata = await setup[1].retrieve_with_metadata(summary["report_ref"])
    assert metadata["session_id"] == "current"


@pytest.mark.asyncio
async def test_proper_rigid_transform_preserves_complex_pose(setup):
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    shift = np.array([12., -30., 17.])
    args = await inputs(setup, of3_content=structure(target_ca=TARGET_CA @ rotation + shift,
                      binder_ca=BINDER_CA @ rotation + shift, swapped=True))
    report, _ = await screen(setup, args)
    assert report["candidates"][0]["status"] == "pass"
    assert report["candidates"][0]["comparisons"]["of3_vs_design"]["binder_pose_ca_rmsd_A"] < 1e-5


@pytest.mark.asyncio
async def test_fold_agreement_cannot_hide_different_pose(setup):
    report, _ = await screen(setup, await inputs(setup, of3_content=structure(binder_ca=BINDER_CA + [6, 0, 0])))
    row = report["candidates"][0]
    assert row["status"] == "fail"
    metric = row["comparisons"]["of3_vs_design"]
    assert metric["binder_internal_ca_rmsd_A"] < 1e-5
    assert metric["binder_pose_ca_rmsd_A"] == pytest.approx(6.)


@pytest.mark.asyncio
async def test_cross_predictor_comparison_required(setup):
    args = await inputs(setup, of3_content=structure(binder_ca=BINDER_CA + [1.5, 0, 0]),
                        boltz_content=structure(binder_ca=BINDER_CA - [1.5, 0, 0], cif=True))
    report, _ = await screen(setup, args)
    assert report["candidates"][0]["reasons"] == ["of3_vs_boltz_pose_above_2_A"]
    assert report["candidates"][0]["status"] == "fail"


@pytest.mark.asyncio
@pytest.mark.parametrize("binder", ["FGHK", TARGET])
async def test_wrong_or_ambiguous_sequence_never_passes(setup, binder):
    report, _ = await screen(setup, await inputs(setup, binder=binder))
    assert report["candidates"][0]["status"] == "error"
    assert "sequences" in report["candidates"][0]["reasons"][0]


@pytest.mark.asyncio
async def test_mismatched_prediction_does_not_abort_other_rows(setup):
    args = await inputs(setup)
    wrong = await inputs(setup, of3_content=structure(binder="FGHK"))
    wrong["candidates"][0]["id"] = "bad"
    args["candidates"].insert(0, wrong["candidates"][0])
    report, _ = await screen(setup, args)
    assert [r["status"] for r in report["candidates"]] == ["error", "pass"]


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["design_ref", "openfold3_ref", "boltz2_ref"])
async def test_missing_results_are_incomplete(setup, field):
    args = await inputs(setup)
    args["candidates"][0].pop(field)
    report, _ = await screen(setup, args)
    assert report["candidates"][0]["status"] == "incomplete"
    assert report["candidates"][0]["complete"] is False


@pytest.mark.asyncio
async def test_early_of3_rejection_needs_no_boltz(setup):
    args = await inputs(setup, of3=.3)
    args["candidates"][0].pop("boltz2_ref")
    report, _ = await screen(setup, args)
    row = report["candidates"][0]
    assert row["status"] == "fail" and not row["complete"]
    assert "boltz" not in row["models"]
    assert row["of3_iptm"] == .3


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "0.9", -.1, 1.1])
async def test_invalid_metadata_score_never_passes(setup, value):
    report, _ = await screen(setup, await inputs(setup, of3=value))
    assert report["candidates"][0]["status"] == "error"


@pytest.mark.asyncio
async def test_missing_metadata_scores_are_incomplete(setup):
    report, _ = await screen(setup, await inputs(setup, of3=None))
    assert report["candidates"][0]["status"] == "incomplete"


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["boltz2", "python_execute", None])
async def test_wrong_or_absent_predictor_provenance_rejected(setup, source):
    report, _ = await screen(setup, await inputs(setup, of3_source=source))
    row = report["candidates"][0]
    assert row["status"] == "incomplete" and "provenance" in row["reasons"][0]


@pytest.mark.asyncio
async def test_caller_scores_not_accepted(setup):
    args = await inputs(setup, of3=.3)
    args["candidates"][0]["of3_iptm"] = .9
    report, _ = await screen(setup, args)
    assert report["candidates"][0]["status"] == "error"


@pytest.mark.asyncio
async def test_nonfinite_coordinates_rejected(setup):
    text = structure().replace("   8.000", "     nan", 1)
    report, _ = await screen(setup, await inputs(setup, of3_content=text))
    assert report["candidates"][0]["status"] == "error"
    assert "Nonfinite coordinates" in report["candidates"][0]["reasons"]


@pytest.mark.asyncio
async def test_fixed_threshold_includes_boundary(setup):
    report, _ = await screen(setup, await inputs(setup, of3=.65, of3_content=structure(binder_ca=BINDER_CA + [2, 0, 0])))
    assert report["candidates"][0]["status"] == "pass"
    report, _ = await screen(setup, await inputs(setup, of3=.6499))
    assert report["candidates"][0]["status"] == "fail"


def test_reflection_is_not_a_proper_rigid_fit():
    reflected = TARGET_CA * [-1, 1, 1]
    rotation, shift = _fit(TARGET_CA, reflected)
    assert np.linalg.det(rotation) == pytest.approx(1.)
    assert _rms(TARGET_CA @ rotation + shift, reflected) > .5


@pytest.mark.asyncio
async def test_original_boltz_cif_required(setup):
    report, _ = await screen(setup, await inputs(setup, boltz_content=structure()))
    assert report["candidates"][0]["status"] == "error"
    assert "original mmCIF" in report["candidates"][0]["reasons"][0]


@pytest.mark.asyncio
async def test_structural_flags_are_separate_from_gate(setup):
    args = await inputs(setup, of3_content=structure(binder_ca=TARGET_CA + [0, 0, 1]),
                        design_content=structure(binder_ca=TARGET_CA + [0, 0, 1], cif=True),
                        boltz_content=structure(binder_ca=TARGET_CA + [0, 0, 1], cif=True))
    args["hotspot_indices"] = [2]
    report, summary = await screen(setup, args)
    row = report["candidates"][0]
    assert row["status"] == "pass" and row["models"]["of3"]["short_contact_flag"]
    assert summary["candidates"][0]["short_contact_models"] == ["design", "of3", "boltz"]
    contact = row["hotspot_contacts"]["of3"][0]
    assert contact["residue"] == "C" and contact["contact_within_4_5_A"]


@pytest.mark.asyncio
async def test_hotspot_coverage_does_not_require_short_distance_flag(setup):
    coordinates = TARGET_CA + [0, 0, 5]
    args = await inputs(setup, of3_content=structure(binder_ca=coordinates),
                        design_content=structure(binder_ca=coordinates, cif=True),
                        boltz_content=structure(binder_ca=coordinates, cif=True))
    args["hotspot_indices"] = [4]
    report, summary = await screen(setup, args)
    row = summary["candidates"][0]
    assert row["short_contact_models"] == []
    assert row["hotspot_contact_summary"] == {
        label: {"checked": 1, "contacting_target_indices": [4]}
        for label in ("design", "of3", "boltz")
    }
    assert summary["field_definitions"] == report["field_definitions"]


@pytest.mark.asyncio
async def test_unmapped_hotspots_are_not_reported_as_missing_contacts(setup):
    _, summary = await screen(setup, await inputs(setup))
    assert summary["candidates"][0]["hotspot_contact_summary"] is None


@pytest.mark.asyncio
async def test_cross_session_target_rejected_without_writes(setup):
    args = await inputs(setup, target_session="other")
    count = len(await setup[1].list_artifacts())
    result = await setup[0].execute("screen_binder_candidates", args, SessionScopedStorage(setup[1], "current"), session_id="current")
    assert result.content_type == ContentType.ERROR
    assert len(await setup[1].list_artifacts()) == count


@pytest.mark.asyncio
async def test_analysis_copy_reads_original_design(setup):
    args = await inputs(setup)
    row = args["candidates"][0]
    original = row["design_ref"]
    row["design_ref"] = await setup[1].store("pdb", structure(binder="FGHK").encode(), {
        "session_id": "current", "source": "convert_structure", "source_ref": original})
    report, _ = await screen(setup, args)
    assert report["candidates"][0]["status"] == "pass"
    assert report["candidates"][0]["models"]["design"]["reference"] == original


@pytest.mark.asyncio
@pytest.mark.parametrize("iptm,expected", [(.8, True), (.3, False), (None, False)])
async def test_needs_boltz_requires_valid_first_stage(setup, iptm, expected):
    args = await inputs(setup, of3=iptm)
    args["candidates"][0].pop("boltz2_ref")
    report, summary = await screen(setup, args)
    assert report["candidates"][0]["needs_boltz"] is expected
    assert summary["candidates"][0]["needs_boltz"] is expected


@pytest.mark.asyncio
async def test_present_boltz_with_missing_ranking_is_incomplete_not_new_inference(setup):
    report, summary = await screen(setup, await inputs(setup, boltz=None))
    assert report["candidates"][0]["status"] == "incomplete"
    assert summary["candidates"][0]["needs_boltz"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("indices", [[0], [5], [True], [1.0], [1, 1]])
async def test_invalid_hotspot_mapping_rejected(setup, indices):
    args = await inputs(setup)
    args["hotspot_indices"] = indices
    result = await setup[0].execute("screen_binder_candidates", args, SessionScopedStorage(setup[1], "current"), session_id="current")
    assert result.content_type == ContentType.ERROR


@pytest.mark.asyncio
async def test_other_session_candidate_is_error_not_a_pass(setup):
    args = await inputs(setup)
    args["candidates"][0]["openfold3_ref"] = await setup[1].store("pdb", structure().encode(), {
        "session_id": "other", "source": "openfold3", "iptm_score": .9})
    report, _ = await screen(setup, args)
    assert report["candidates"][0]["status"] == "error"
    assert report["candidates"][0]["needs_boltz"] is False


@pytest.mark.asyncio
async def test_full_audit_tracks_requested_predictions_independently_of_gate(setup):
    args = await inputs(setup, of3=.3)
    args["screen_mode"] = "full_audit"
    boltz_ref = args["candidates"][0].pop("boltz2_ref")
    partial, partial_summary = await screen(setup, args)
    row = partial["candidates"][0]
    assert row["status"] == "fail"
    assert row["sequence_match"] is None
    assert row["needs_boltz"] is True
    for result in (partial, partial_summary):
        assert result["pending_boltz_ids"] == ["new_design"]
        assert result["screen_mode"] == "full_audit"
        assert result["audit_complete"] is False

    args["candidates"][0]["boltz2_ref"] = boltz_ref
    final, final_summary = await screen(setup, args)
    row = final["candidates"][0]
    assert row["status"] == "fail"
    assert row["sequence_match"] is True
    assert row["reasons"] == partial["candidates"][0]["reasons"]
    for result in (final, final_summary):
        assert result["pending_boltz_ids"] == []
        assert result["audit_complete"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "omit_of3", "expected_status", "expected_match"),
    [
        ({}, True, "incomplete", None),
        ({"of3_source": "python_execute"}, False, "incomplete", None),
        ({"of3_content": structure(binder="FGHK")}, False, "error", False),
    ],
)
async def test_full_audit_preserves_missing_and_invalid_of3_results(
    setup, overrides, omit_of3, expected_status, expected_match
):
    args = await inputs(setup, **overrides)
    args["screen_mode"] = "full_audit"
    del args["candidates"][0]["boltz2_ref"]
    if omit_of3:
        del args["candidates"][0]["openfold3_ref"]
    report, summary = await screen(setup, args)
    assert report["candidates"][0]["status"] == expected_status
    assert report["candidates"][0]["sequence_match"] is expected_match
    assert report["pending_boltz_ids"] == ["new_design"]
    assert summary["audit_complete"] is False


@pytest.mark.asyncio
async def test_full_audit_incomplete_when_boltz2_missing_score(setup):
    args = await inputs(setup, of3=.3, boltz=None)
    args["screen_mode"] = "full_audit"
    report, summary = await screen(setup, args)
    assert report["candidates"][0]["sequence_match"] is True
    assert report["candidates"][0]["missing"] == ["boltz_ranking"]
    assert summary["pending_boltz_ids"] == []
    assert summary["audit_complete"] is False


@pytest.mark.asyncio
async def test_invalid_screen_mode_rejected(setup):
    args = await inputs(setup)
    args["screen_mode"] = "any"
    registry, storage = setup
    result = await registry.execute("screen_binder_candidates", args, SessionScopedStorage(storage, "current"), session_id="current")
    assert result.content_type == ContentType.ERROR


@pytest.mark.asyncio
async def test_invalid_of3_does_not_discard_provided_valid_boltz(setup):
    args = await inputs(setup, of3_content=structure(binder="FGHK"))
    args["screen_mode"] = "full_audit"
    report, summary = await screen(setup, args)
    row = report["candidates"][0]
    assert row["status"] == "error"
    assert row["sequence_match"] is False
    assert row["missing"] == ["of3", "of3_iptm"]
    assert set(row["comparisons"]) == {"boltz_vs_design"}
    assert summary["pending_boltz_ids"] == []
    assert summary["audit_complete"] is False


def test_score_table_preserves_ties_raw_scores_and_missing_values():
    rows = [
        {"id": "missing"}, {"id": "mixed", "boltz_ranking": .8},
        {"id": "a", "of3_iptm": .82451, "boltz_ranking": .65},
        {"id": "b", "of3_iptm": .82451, "boltz_ranking": .70},
        {"id": "c", "of3_iptm": .82450, "boltz_ranking": .8},
        {"id": "d", "of3_iptm": .82451},
    ]
    result = _score_table(rows)
    assert [r["id"] for r in result["score_table"]] == ["b", "a", "d", "c", "mixed", "missing"]
    assert result["best_score_ids"] == {"of3_iptm": ["b", "a", "d"], "boltz_ranking": ["c", "mixed"]}
    assert result["score_table"][-1] == {"id": "missing", "of3_iptm": None, "boltz_ranking": None}
    assert _score_table([{"id": "none"}])["best_score_ids"] == {"of3_iptm": [], "boltz_ranking": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [10, 32])
async def test_score_table_survives_actual_registry_response_cap(setup, count):
    registry, storage = setup
    args = await inputs(setup)
    template = args["candidates"][0]
    # Distinct valid IDs deliberately reuse coordinate refs to exercise display budgeting.
    args["candidates"] = [dict(template, id=f"design_{i}") for i in range(count)]
    result = await registry.execute("screen_binder_candidates", args, SessionScopedStorage(storage, "current"), session_id="current")
    table = result.data["score_table"]
    report = json.loads(await storage.retrieve(result.data["report_ref"]))
    assert report["score_table"] == table
    assert report["best_score_ids"] == result.data["best_score_ids"]
    rendered = result.to_tool_response()
    assert "characters elided" in rendered
    assert json.dumps(table) in rendered
    assert len(table) == count and {r["id"] for r in table} == {c["id"] for c in args["candidates"]}
    assert all(set(row) == {"id", "of3_iptm", "boltz_ranking"} for row in table)


@pytest.mark.asyncio
async def test_configurable_criteria_are_applied_and_recorded(setup):
    args = await inputs(setup, of3=.6, of3_content=structure(binder_ca=BINDER_CA + [2.5, 0, 0]))
    args.update(minimum_of3_iptm=.55, maximum_each_pose_rmsd_A=3.0)
    report, summary = await screen(setup, args)
    assert report["candidates"][0]["status"] == "pass"
    assert report["criteria"] == summary["criteria"]
    assert report["criteria"]["minimum_of3_iptm"] == .55
    assert report["criteria"]["maximum_each_pose_rmsd_A"] == 3.0
    # Criteria must not leak into the next invocation.
    report, _ = await screen(setup, await inputs(setup, of3=.6))
    assert report["candidates"][0]["status"] == "fail"


@pytest.mark.asyncio
@pytest.mark.parametrize("key,value", [("minimum_of3_iptm", 1.1), ("minimum_of3_iptm", True),
    ("maximum_each_pose_rmsd_A", -1), ("maximum_each_pose_rmsd_A", float("nan")),
    ("maximum_each_pose_rmsd_A", float("inf"))])
async def test_invalid_criteria_rejected(setup, key, value):
    args = await inputs(setup)
    args[key] = value
    result = await setup[0].execute("screen_binder_candidates", args, SessionScopedStorage(setup[1], "current"), session_id="current")
    assert result.content_type == ContentType.ERROR


@pytest.mark.asyncio
async def test_parsing_and_geometry_run_off_event_loop(setup, monkeypatch):
    import threading
    import api.tools.binder_quality as quality
    main = threading.get_ident()
    for name in ("_structure", "_compare", "_flags"):
        original = getattr(quality, name)
        def checked(*args, _original=original):
            assert threading.get_ident() != main
            return _original(*args)
        monkeypatch.setattr(quality, name, checked)
    report, _ = await screen(setup, await inputs(setup))
    assert report["candidates"][0]["status"] == "pass"


@pytest.mark.asyncio
async def test_screen_recomputes_current_artifacts_even_in_replay_mode(setup, tmp_path):
    from api.tools.mock_registry import CachingRegistry
    registry, storage = setup
    args = await inputs(setup)
    cached = CachingRegistry(base_registry=registry, cache_dir=tmp_path, mode="replay")
    result = await cached.execute("screen_binder_candidates", args, SessionScopedStorage(storage, "current"), session_id="current")
    assert result.content_type == ContentType.JSON, result.data
    report = json.loads(await storage.retrieve(result.data["report_ref"]))
    assert report["candidates"][0]["status"] == "pass"


@pytest.mark.asyncio
@pytest.mark.parametrize("read_shared", [False, True])
async def test_shared_screen_inputs_follow_storage_read_policy(setup, read_shared):
    registry, base = setup
    args = await inputs(setup)
    for obj in [args, args["candidates"][0]]:
        for key, old in list(obj.items()):
            if not key.endswith("_ref"):
                continue
            content, meta = await base.retrieve_with_metadata(old)
            obj[key] = await base.store(base.get_data_type(old), content, {**meta, "session_id": None})
    count = len(await base.list_artifacts())
    storage = SessionScopedStorage(base, "rollout", read_shared=read_shared)
    result = await registry.execute("screen_binder_candidates", args, storage, session_id="rollout")
    if not read_shared:
        assert result.content_type == ContentType.ERROR
        assert len(await base.list_artifacts()) == count
        return
    assert result.content_type == ContentType.JSON, result.data
    report = json.loads(await storage.retrieve(result.data["report_ref"]))
    assert report["candidates"][0]["status"] == "pass"
    _, meta = await base.retrieve_with_metadata(result.data["report_ref"])
    assert meta["session_id"] == "rollout"


@pytest.mark.asyncio
async def test_duplicate_scores_are_excluded_from_ranking(setup):
    args = await inputs(setup, of3=.7, boltz=.8)
    duplicate_args = await inputs(setup, of3=.99, boltz=.99)
    args["candidates"].extend(duplicate_args["candidates"])
    report, summary = await screen(setup, args)
    assert report["candidates"][1]["status"] == "error"
    assert summary["score_table"] == [{"id": "new_design", "of3_iptm": .7, "boltz_ranking": .8}]
    assert summary["best_score_ids"] == {"of3_iptm": ["new_design"], "boltz_ranking": ["new_design"]}
    assert not summary["audit_complete"]


@pytest.mark.asyncio
async def test_missing_ids_are_not_treated_as_duplicates(setup):
    args = await inputs(setup)
    missing = {k:v for k,v in args["candidates"][0].items() if k != "id"}
    args["candidates"] = [missing, dict(missing)]
    report, summary = await screen(setup, args)
    assert all(row["status"] == "error" for row in report["candidates"])
    assert all("Duplicate candidate id" not in row["reasons"] for row in report["candidates"])
    assert summary["score_table"] == []
