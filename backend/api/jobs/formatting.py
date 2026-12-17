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

"""Human- and agent-readable status formatting for background jobs.

Shared by ``job_status`` across all BackgroundTool types (``MDeq``, ``MDsm``,
``DockLib``, and future chunked or service-backed background jobs).
"""

from __future__ import annotations

from typing import Any


def describe_preparation(result: dict[str, Any]) -> str:
    prep = result.get("preparation") or {}
    if prep.get("solvent") != "explicit":
        return ""
    ions = ", ".join(f"{n} {name}" for name, n in (prep.get("ions") or {}).items()) or "no ions"
    text = (
        f"System: {prep.get('atoms')} atoms, {prep.get('waters')} waters, {ions}, "
        f"{prep.get('box_shape')} box of {prep.get('box_volume_nm3')} nm^3"
        f"{' (the input solvent and box, used as given)' if prep.get('solvated_input') else ''}."
    )
    if prep.get("net_charge") is not None:
        text += f" Net charge before ions: {prep['net_charge']:+g}."
    ligands = prep.get("ligands") or []
    if ligands:
        parts = [
            f"{l.get('name')} ({l.get('resname')}, {l.get('atoms')} atoms, formal charge "
            f"{l.get('formal_charge'):+d}, {str(l.get('charge_method')).upper()} charges"
            f"{' from cache' if l.get('charges_cached') else ''} in {l.get('charge_seconds')} s)"
            for l in ligands
        ]
        text += (
            f" Ligands: {'; '.join(parts)}; force field {prep.get('small_molecule_forcefield')} with the "
            "protein's AMBER-FB15 (a mixed pairing), protonation as given."
        )
    return text


def describe_ligand_chunks(result: dict[str, Any], chunks: list[dict[str, Any]]) -> str:
    measured = [c for c in chunks if c.get("ligand_rmsd_nm_max") is not None]
    if not measured:
        return ""
    worst = max(measured, key=lambda c: c["ligand_rmsd_nm_max"])
    return (
        f"Ligand RMSD in the pocket: at most {worst['ligand_rmsd_nm_max']} nm (in {worst['name']}), "
        f"latest chunk mean {measured[-1].get('ligand_rmsd_nm_mean')} nm."
    )


def describe_convergence(result: dict[str, Any]) -> str:
    convergence = result.get("convergence")
    if not convergence:
        return ""
    if convergence.get("passed") is None:
        return f"Convergence: not judged ({convergence.get('reason')})."
    checks = ", ".join(
        f"{c['name']} {c['value']} {'ok' if c['passed'] else 'FAILED, limit ' + str(c['limit'])}"
        for c in convergence.get("checks") or []
    )
    verdict = "passed" if convergence["passed"] else "FAILED -- run longer before production"
    return f"Convergence {verdict}: {checks}."


def describe_chunks(result: dict[str, Any]) -> str:
    refs = result.get("chunk_refs") or {}
    total = result.get("chunk_count") or len(refs)
    names = ", ".join(refs[name] for name in sorted(refs))
    return (
        f"{len(refs)} of {total} XTC chunks stored ({names}), each with its energy log, on topology "
        f"{result.get('recorded_topology_ref')} (python_execute can read them now)."
    )


def _describe_dock_running(progress: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    if progress.get("total_compounds") is not None:
        done = progress.get("compounds_done", 0)
        total = progress.get("total_compounds")
        docked = progress.get("docked", 0)
        failed = progress.get("failed", 0)
        extra = f" ({docked} docked, {failed} failed)" if (docked or failed) else ""
        lines.append(f"Processed {done} of {total} compound(s){extra}.")
    if progress.get("best_affinity_kcal_mol") is not None:
        lines.append(f"Best affinity so far: {float(progress['best_affinity_kcal_mol']):.2f} kcal/mol.")
    return lines


def _describe_dock_completed(result: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    docked = result.get("docked")
    requested = result.get("requested")
    failed = result.get("failed") or 0
    receptor_ref = result.get("receptor_ref")
    summary = f"Docked {docked} of {requested} compound(s) into {receptor_ref}"
    if failed:
        summary += f" ({failed} failed)"
    summary += "."
    lines.append(summary)

    outputs: list[str] = []
    if result.get("poses_ref"):
        outputs.append(f"poses {result['poses_ref']}")
    if result.get("scores_ref"):
        outputs.append(f"scores {result['scores_ref']}")
    if result.get("pdbqt_ref"):
        outputs.append(f"pdbqt {result['pdbqt_ref']}")
    if outputs:
        lines.append(f"Outputs: {', '.join(outputs)}.")

    if result.get("top_affinity_kcal_mol") is not None:
        lines.append(f"Top affinity: {float(result['top_affinity_kcal_mol']):.2f} kcal/mol.")

    pb = result.get("pose_validation")
    if isinstance(pb, dict) and pb.get("total"):
        pb_failed = pb.get("failed") or 0
        pb_tail = f" ({pb_failed} failed)" if pb_failed else ""
        pb_mode = pb.get("mode")
        pb_scope = pb.get("scope")
        pb_total_docked = pb.get("total_docked")
        if pb_mode == "fast":
            if pb_scope and pb_scope != "all" and pb_total_docked:
                qualifier = f" geometry/clash (top {pb['total']} of {pb_total_docked})"
            else:
                qualifier = " geometry/clash"
        else:
            qualifier = ""
        lines.append(
            f"PoseBusters{qualifier} validation: {pb.get('passed', 0)}/{pb['total']} passed{pb_tail}."
        )

    top_hits = result.get("top_hits") or []
    if top_hits:
        preview = "; ".join(
            f"{h.get('compound')}: {float(h['affinity_kcal_mol']):.2f} kcal/mol"
            f"{' (' + h['pose_ref'] + ')' if h.get('pose_ref') else ''}"
            for h in top_hits[:5]
            if h.get("affinity_kcal_mol") is not None
        )
        if preview:
            lines.append(f"Top hits: {preview}.")

    hints: list[str] = []
    if result.get("poses_ref") and receptor_ref:
        hints.append(
            f"pharmacophore_model(poses_ref='{result['poses_ref']}', receptor_ref='{receptor_ref}')"
        )
    if result.get("scores_ref"):
        hints.append(f"aevom.load_df('{result['scores_ref']}')")
    if hints:
        lines.append(f"Next: {' or '.join(hints)}.")
    return lines


def _describe_gnina_completed(result: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    total = result.get("total_poses") or 0
    model = result.get("cnn_model") or "default"
    mode = "minimized" if result.get("minimized") else "score_only"
    hw = "GPU" if result.get("gpu_accelerated") else "CPU"
    lines.append(f"GNINA rescored {total} pose(s) ({model}, {mode}, {hw}).")
    outputs = []
    if result.get("poses_ref"):
        outputs.append(f"poses {result['poses_ref']}")
    if result.get("scores_ref"):
        outputs.append(f"scores {result['scores_ref']}")
    if outputs:
        lines.append(f"Outputs: {', '.join(outputs)}.")
    if result.get("top_cnn_vs") is not None:
        lines.append(
            f"Top CNN_VS: {float(result['top_cnn_vs']):.3f} "
            f"(CNNscore={result.get('top_cnn_score')}, CNNaffinity={result.get('top_cnn_affinity')})."
        )
    return lines


def _describe_ensemble_completed(result: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    docked = result.get("docked") or 0
    requested = result.get("requested") or 0
    n_conf = len(result.get("conformers") or [])
    agg = result.get("aggregation") or "boltzmann"
    lines.append(
        f"Ensemble docked {docked}/{requested} compound(s) across {n_conf} conformer(s) "
        f"(aggregation={agg}, GNINA={'on' if result.get('rescore_gnina') else 'off'})."
    )
    outputs = []
    if result.get("poses_ref"):
        outputs.append(f"poses {result['poses_ref']}")
    if result.get("scores_ref"):
        outputs.append(f"scores {result['scores_ref']}")
    if outputs:
        lines.append(f"Outputs: {', '.join(outputs)}.")
    if result.get("top_cnn_vs") is not None:
        lines.append(f"Top CNN_VS: {float(result['top_cnn_vs']):.3f}.")
    elif result.get("top_affinity_kcal_mol") is not None:
        lines.append(f"Top affinity: {float(result['top_affinity_kcal_mol']):.2f} kcal/mol.")
    return lines


def describe_job(job: dict[str, Any]) -> str:
    """Format a background job row into a concise status report."""
    progress = job.get("progress") or {}
    status = job["status"]
    job_type = job.get("job_type") or job.get("tool_name") or "job"
    lines = [f"{job_type} job {job['id']}: {status}."]
    result = job.get("result") or {}

    if status == "pending" and progress.get("waiting_for"):
        lines.append(
            f"Waiting for job {progress['waiting_for']} to finish; it starts by itself then."
        )

    if status in ("queued_upstream", "running"):
        if progress.get("queue_position", -1) > 0:
            lines.append(f"Queued behind {progress['queue_position']} other job(s).")
        if progress.get("phase"):
            phase = str(progress["phase"])
            pct = 100 * float(progress.get("fraction") or 0)
            if phase == "finalizing":
                lines.append(
                    f"Phase: finalizing (aggregating poses, validating geometry, and writing outputs), {pct:.0f}% done."
                )
            else:
                lines.append(f"Phase: {phase}, {pct:.0f}% done.")
        if job_type == "DockLib":
            lines.extend(_describe_dock_running(progress))
        elif job_type == "GninaRescore":
            if progress.get("total_poses") is not None:
                lines.append(
                    f"Rescored {progress.get('poses_done', 0)} of {progress['total_poses']} pose(s)."
                )
        elif job_type == "EnsembleDock":
            if progress.get("total_conformers") is not None:
                lines.append(
                    f"Completed {progress.get('conformers_done', 0)} of {progress['total_conformers']} receptor conformer(s)."
                )
        elif job_type == "SynthonScreen":
            if progress.get("stage"):
                lines.append(f"Open V-SYNTHES stage: {progress['stage']}.")
        else:
            if progress.get("simulated_ps") is not None:
                lines.append(f"Simulated {progress['simulated_ps']} of {progress.get('total_ps')} ps.")
            if progress.get("ns_per_day"):
                engine = " with cuPotential" if progress.get("engine") == "cupotential" else ""
                lines.append(
                    f"Speed {progress['ns_per_day']} ns/day on {progress.get('platform')}{engine} "
                    f"({progress.get('device')})."
                )
            if progress.get("eta_s") is not None:
                lines.append(f"About {progress['eta_s']:.0f} s to go.")
            if result.get("chunk_refs"):
                lines.append(describe_chunks(result))
            ligand_chunks = describe_ligand_chunks(result, progress.get("chunks") or [])
            if ligand_chunks:
                lines.append(ligand_chunks)

    for warning in progress.get("warnings") or []:
        lines.append(f"Warning ({warning.get('code')}): {warning.get('message')}")

    if status in ("failed", "cancelled"):
        lines.append(f"Error: {job.get('error')}")

    if status == "completed" and job_type == "DockLib":
        lines.extend(_describe_dock_completed(result))
    elif status == "completed" and job_type == "GninaRescore":
        lines.extend(_describe_gnina_completed(result))
    elif status == "completed" and job_type == "EnsembleDock":
        lines.extend(_describe_ensemble_completed(result))
    elif status == "completed" and job_type == "SynthonScreen":
        hits = result.get("hits") or []
        lines.append(
            f"Open V-SYNTHES completed: {len(hits)} hit(s) "
            f"(poses_sdf={result.get('poses_sdf_ref')}, report={result.get('report_ref')})."
        )
    elif status == "completed" and job_type == "MDsm":
        lines.append(
            f"Playback: topology {result.get('topology_ref')} and trajectory {result.get('trajectory_ref')} "
            f"({result.get('viewing_frames')} frames, every {result.get('viewing_stride')} of "
            f"{result.get('frames')}; protein only, imaged and superposed). Full trajectory: "
            f"{describe_chunks(result)} Final state {result.get('checkpoint_ref')}. "
            f"Ran on {result.get('platform')} ({result.get('device')}), seed {result.get('seed')}. "
            "The user can play it by clicking the job in the Task strip."
        )
        if result.get("hydration_sites_ref"):
            sys_hint = (
                f" (equilibrated system: {result['system_ref']})"
                if result.get("system_ref")
                else ""
            )
            lines.append(
                f"Hydration map: {result['hydration_sites_ref']}"
                f" ({result.get('hydration_sites')} site(s)){sys_hint}."
            )
        if result.get("ligands_ref"):
            lines.append(f"Ligands at the end, with their charges: {result['ligands_ref']}.")
        ligand_chunks = describe_ligand_chunks(result, progress.get("chunks") or [])
        if ligand_chunks:
            lines.append(ligand_chunks)
    elif status == "completed" and (
        job_type == "MDeq" or result.get("trajectory_ref") is not None
    ):
        lines.append(
            f"Outputs: topology {result.get('topology_ref')} (the first recorded frame, not the final "
            f"structure) and trajectory {result.get('trajectory_ref')} ({result.get('frames')} frames of "
            f"{result.get('trajectory_atoms') or result.get('atoms')} protein atoms), energy log "
            f"{result.get('state_ref')}, equilibrated system {result.get('system_ref')} and OpenMM state "
            f"{result.get('checkpoint_ref')}"
            f"{', ligands with their charges ' + result['ligands_ref'] if result.get('ligands_ref') else ''}. "
            f"Ran on {result.get('platform')} ({result.get('device')}), seed {result.get('seed')}. "
            "The user can play the trajectory by clicking the job in the Task strip."
        )
        for line in (describe_preparation(result), describe_convergence(result)):
            if line:
                lines.append(line)
    elif status == "completed":
        refs = [r for r in (result.get("artifact_refs") or []) if r]
        if refs:
            lines.append(f"Outputs: {', '.join(refs)}.")

    return " ".join(lines)
