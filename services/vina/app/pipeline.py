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

"""Auto-routing docking pipeline.

Implements the ``/dock-auto`` logic: given raw PDB/PDBQT + SDF,
automatically selects the optimal docking strategy based on GPU
availability and ligand flexibility (rotatable bond count).

If the receptor is already in PDBQT format (e.g. pre-prepared training
data), the preparation step is skipped entirely to avoid double-
preparation that can corrupt the file and trigger false size-limit
rejections.

Four docking cases:
    1. CPU + rot_bonds <= threshold  ->  input pose + Meeko torsion tree + Vina flexible
    2. CPU + rot_bonds >  threshold  ->  RDKit conformer ensemble + Vina rigid batch
    3. GPU + rot_bonds <= threshold  ->  input pose + Meeko torsion tree + Uni-Dock flexible
    4. GPU + rot_bonds >  threshold  ->  nvMolKit conformer ensemble + Uni-Dock rigid batch

Only case 4 generates conformers on the GPU, and it does so in a separate
worker process (see ``conformer_client``); the flexible cases dock the pose in
the SDF (embedded with RDKit only when it arrives as SMILES).

Result dicts may carry a ``_diagnostics`` key for internal verification. It is
not part of ``DockResponse`` and is never returned to API clients.
"""

import logging
import os
import threading
import time
from typing import Optional, Sequence, Tuple

from rdkit import Chem

from .conformer import generate_conformers_with_report
from .docking import (
    DEFAULT_SEED,
    GPU_SEARCH_MODE,
    SCORE_MODES,
    UNIDOCK_SEARCH_MODE,
    VINA_GPU_ENABLED,
    run_docking,
    run_library_batch_docking,
    run_rigid_batch_docking,
    validate_docking_params,
    DockingValidationError,
)
from .poses import add_pose_sdfs
from .preparation import (
    count_rotatable_bonds,
    is_pdbqt,
    normalize_flex_residue,
    prepare_ligand,
    prepare_ligand_rigid,
    prepare_ligand_states,
    prepare_receptor,
    prepare_receptor_flex,
    validate_pdbqt_receptor,
    PDBQTValidationError,
)

logger = logging.getLogger(__name__)

DEFAULT_ROT_BOND_THRESHOLD = int(os.environ.get("ROT_BOND_THRESHOLD", "15"))
DEFAULT_CONFORMER_COUNT = int(os.environ.get("CONFORMER_COUNT", "50"))


def run_auto_dock(
    receptor_pdb: str,
    ligand_sdf: str,
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    exhaustiveness: int = 32,
    num_modes: int = 9,
    energy_range: float = 3.0,
    num_conformers: int = DEFAULT_CONFORMER_COUNT,
    rot_bond_threshold: int = DEFAULT_ROT_BOND_THRESHOLD,
    score_mode: str = "search",
    remove_water: bool = True,
    remove_heteroatoms: bool = True,
    *,
    ph: float = 7.4,
    ionize: bool = True,
    enumerate_states: bool = False,
    max_states: int = 4,
    seed: int = DEFAULT_SEED,
    scoring: str = "vina",
    hydrate: bool = False,
    flex_residues: Optional[Sequence[str]] = None,
    search_mode: Optional[str] = None,
) -> dict:
    """Run the full docking pipeline with automatic strategy selection.

    Accepts either raw PDB **or** pre-prepared PDBQT as the receptor.
    When the input is already PDBQT (detected via :func:`is_pdbqt`),
    preparation is skipped to avoid double-conversion and false
    size-limit rejections.
    """
    start_time = time.time()
    effective_scoring = "ad4" if hydrate else scoring
    requested_flex = list(flex_residues or [])

    # ------------------------------------------------------------------ #
    # 1. Prepare receptor (rigid or Meeko Polymer flexible; skip if PDBQT)
    # ------------------------------------------------------------------ #
    flex_pdbqt: Optional[str] = None
    normalized_flex: list[str] = []
    if requested_flex:
        if is_pdbqt(receptor_pdb):
            return _error_response(
                "flex_residues requires raw PDB receptor input so Meeko Polymer "
                "can split the flexible side chains from the rigid receptor.",
                start_time,
            )
        try:
            normalized_flex = [normalize_flex_residue(r) for r in requested_flex]
        except ValueError as exc:
            return _error_response(str(exc), start_time)
        receptor_pdbqt, flex_pdbqt, _n_atoms, receptor_error = prepare_receptor_flex(
            receptor_pdb,
            normalized_flex,
            remove_water=remove_water,
            remove_heteroatoms=remove_heteroatoms,
            ph=ph,
        )
        if receptor_error or not receptor_pdbqt or not flex_pdbqt:
            return _error_response(
                f"Flexible receptor preparation failed: {receptor_error or 'empty PDBQT'}",
                start_time,
            )
    elif is_pdbqt(receptor_pdb):
        logger.info("Receptor detected as PDBQT — skipping preparation")
        try:
            validate_pdbqt_receptor(receptor_pdb)
        except PDBQTValidationError as e:
            return _error_response(
                f"Pre-prepared PDBQT validation failed: {e}",
                start_time,
            )
        receptor_pdbqt = receptor_pdb
    else:
        receptor_pdbqt, _n_atoms, receptor_error = prepare_receptor(
            receptor_pdb,
            remove_water=remove_water,
            remove_heteroatoms=remove_heteroatoms,
            ph=ph,
        )
        if receptor_error:
            return _error_response(
                f"Receptor preparation failed: {receptor_error}",
                start_time,
            )
        if not receptor_pdbqt:
            return _error_response(
                "Receptor preparation returned empty PDBQT",
                start_time,
            )

    # ------------------------------------------------------------------ #
    # 2. Parse ligand and count rotatable bonds
    # ------------------------------------------------------------------ #
    try:
        rot_bonds = count_rotatable_bonds(ligand_sdf)
    except ValueError as e:
        return _error_response(str(e), start_time)

    if score_mode not in SCORE_MODES:
        return _error_response(
            f"Unknown score_mode {score_mode!r}; expected one of {', '.join(SCORE_MODES)}",
            start_time,
        )

    use_ensemble = rot_bonds > rot_bond_threshold and score_mode == "search"
    requires_cpu_vina = (effective_scoring == "ad4") or bool(flex_pdbqt) or hydrate
    use_gpu = VINA_GPU_ENABLED and not requires_cpu_vina

    docking_mode = "rigid_ensemble" if use_ensemble else "flexible"
    logger.info(
        f"Auto-dock: rot_bonds={rot_bonds}, threshold={rot_bond_threshold}, "
        f"gpu={use_gpu}, mode={docking_mode}, score_mode={score_mode}, "
        f"scoring={effective_scoring}, hydrate={hydrate}, flex={normalized_flex}, seed={seed}"
    )

    # ------------------------------------------------------------------ #
    # 3. Prepare ligand microstates (pH ionization + tautomerization)
    # ------------------------------------------------------------------ #
    preserve_pose = score_mode != "search"
    ligand_states, prep_err = prepare_ligand_states(
        sdf_content=ligand_sdf,
        add_hydrogens=True,
        ph=ph,
        ionize=ionize and not preserve_pose,
        enumerate_states=enumerate_states and not preserve_pose,
        max_states=max_states,
        seed=seed,
        hydrate=hydrate,
        preserve_pose=preserve_pose,
    )
    if prep_err or not ligand_states:
        return _error_response(
            f"Ligand preparation failed: {prep_err or 'empty PDBQT'}", start_time
        )

    # ------------------------------------------------------------------ #
    # 4. Branch: flexible vs rigid-ensemble
    # ------------------------------------------------------------------ #
    if use_ensemble:
        result = _run_ensemble_path(
            receptor_pdbqt=receptor_pdbqt,
            flex_pdbqt=flex_pdbqt,
            ligand_states=ligand_states,
            center=center,
            size=size,
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            energy_range=energy_range,
            num_conformers=num_conformers,
            use_gpu=use_gpu,
            rot_bonds=rot_bonds,
            start_time=start_time,
            scoring=effective_scoring,
            hydrate=hydrate,
            seed=seed,
            search_mode=search_mode,
        )
    else:
        result = _run_flexible_path(
            receptor_pdbqt=receptor_pdbqt,
            flex_pdbqt=flex_pdbqt,
            ligand_states=ligand_states,
            center=center,
            size=size,
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            energy_range=energy_range,
            use_gpu=use_gpu,
            rot_bonds=rot_bonds,
            start_time=start_time,
            score_mode=score_mode,
            scoring=effective_scoring,
            hydrate=hydrate,
            seed=seed,
            search_mode=search_mode,
        )

    if result.get("success"):
        gpu_used = bool(result.get("gpu_accelerated"))
        result["engine"] = "unidock" if gpu_used else "vina"
        result["scoring_function"] = effective_scoring
        result["seed"] = int(seed) if (seed is not None and int(seed) > 0) else None
        result["hydrated"] = bool(hydrate)
        result["flex_residues"] = normalized_flex
        if gpu_used:
            result["search_mode"] = search_mode or (
                UNIDOCK_SEARCH_MODE if use_ensemble else GPU_SEARCH_MODE
            )
            result["effective_exhaustiveness"] = None
        else:
            result["search_mode"] = None
            result["effective_exhaustiveness"] = (
                int(exhaustiveness) if score_mode == "search" else None
            )
        poses = result.get("poses") or []
        if poses:
            result["docked_smiles"] = poses[0].get("docked_smiles")
            result["formal_charge"] = poses[0].get("formal_charge")
        return add_pose_sdfs(result, ligand_sdf)
    return result


# ---------------------------------------------------------------------- #
# Flexible docking (cases 1 & 3)
# ---------------------------------------------------------------------- #


def _run_flexible_path(
    *,
    receptor_pdbqt: str,
    flex_pdbqt: Optional[str],
    ligand_states: list[dict],
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    exhaustiveness: int,
    num_modes: int,
    energy_range: float,
    use_gpu: bool,
    rot_bonds: int,
    start_time: float,
    score_mode: str = "search",
    scoring: str = "vina",
    hydrate: bool = False,
    seed: int = DEFAULT_SEED,
    search_mode: Optional[str] = None,
) -> dict:
    """Standard flexible docking via Meeko torsion tree + Vina/Uni-Dock.

    Supports docking one dominant protonation/tautomer state or merging
    ranked poses across multiple enumerated microstates.
    """
    all_poses: list[dict] = []
    any_gpu_used = False
    last_error: Optional[str] = None

    for state in ligand_states:
        ligand_pdbqt = state["pdbqt"]
        try:
            validate_docking_params(
                receptor_pdbqt,
                ligand_pdbqt,
                size,
                exhaustiveness if score_mode == "search" else 1,
                flex_pdbqt=flex_pdbqt,
            )
        except DockingValidationError as e:
            last_error = str(e)
            continue

        success, poses, _best_aff, _exec_ms, gpu_used, error = run_docking(
            receptor_pdbqt=receptor_pdbqt,
            ligand_pdbqt=ligand_pdbqt,
            center=center,
            size=size,
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            energy_range=energy_range,
            score_mode=score_mode,
            flex_pdbqt=flex_pdbqt,
            scoring=scoring,
            hydrate=hydrate,
            seed=seed,
            search_mode=search_mode,
        )
        if not success or not poses:
            last_error = error or "Docking returned no poses"
            continue

        any_gpu_used = any_gpu_used or gpu_used
        for p in poses:
            all_poses.append({
                "rank": p.rank,
                "affinity": p.affinity,
                "rmsd_lb": p.rmsd_lb,
                "rmsd_ub": p.rmsd_ub,
                "pdbqt": p.pdbqt,
                "flex_pdbqt": p.flex_pdbqt,
                "retained_waters": list(p.retained_waters),
                "displaced_waters_count": int(p.displaced_waters_count),
                "docked_smiles": state["smiles"],
                "formal_charge": state["formal_charge"],
                "_state_sdf": state["sdf"],
            })

    total_ms = int((time.time() - start_time) * 1000)
    if not all_poses:
        return _error_response(
            f"Docking failed: {last_error or 'no poses produced'}",
            start_time,
            gpu_used=any_gpu_used,
        )

    all_poses.sort(key=lambda p: p["affinity"])
    all_poses = all_poses[:num_modes]
    for idx, p in enumerate(all_poses, start=1):
        p["rank"] = idx

    return {
        "success": True,
        "gpu_accelerated": any_gpu_used,
        "execution_time_ms": total_ms,
        "poses": all_poses,
        "best_affinity": all_poses[0]["affinity"],
        "docking_mode": "flexible" if score_mode == "search" else score_mode,
        "conformers_generated": 0,
        "best_conformer_idx": 0,
        "rotatable_bonds": rot_bonds,
        "error": None,
    }


# ---------------------------------------------------------------------- #
# Rigid ensemble docking (cases 2 & 4)
# ---------------------------------------------------------------------- #


def _run_ensemble_path(
    *,
    receptor_pdbqt: str,
    flex_pdbqt: Optional[str],
    ligand_states: list[dict],
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    exhaustiveness: int,
    num_modes: int,
    energy_range: float,
    num_conformers: int,
    use_gpu: bool,
    rot_bonds: int,
    start_time: float,
    scoring: str = "vina",
    hydrate: bool = False,
    seed: int = DEFAULT_SEED,
    search_mode: Optional[str] = None,
) -> dict:
    """Conformer ensemble generation + rigid batch docking."""
    per_state_confs = max(1, num_conformers // max(1, len(ligand_states)))
    best_pose_dict: Optional[dict] = None
    best_affinity: Optional[float] = None
    best_conf_idx = 0
    total_confs = 0
    any_gpu_used = False
    diagnostics: dict = {}
    last_error: Optional[str] = None

    for state in ligand_states:
        mol = Chem.MolFromMolBlock(state["sdf"], removeHs=False)
        if mol is None:
            last_error = "Failed to parse ligand SDF for conformer generation"
            continue

        conformer_mols, conformer_report = generate_conformers_with_report(
            mol,
            num_conformers=per_state_confs,
            use_gpu=use_gpu,
            seed=seed,
        )
        diagnostics["conformer"] = conformer_report.as_dict()
        if not conformer_mols:
            last_error = "Conformer generation failed — no conformers produced"
            continue

        rigid_pdbqts: list[str] = []
        for i, conf_mol in enumerate(conformer_mols):
            pdbqt, err = prepare_ligand_rigid(conf_mol, hydrate=hydrate)
            if err or not pdbqt:
                logger.warning(f"Skipping conformer {i}: {err}")
                continue
            rigid_pdbqts.append(pdbqt)

        if not rigid_pdbqts:
            last_error = "All conformers failed rigid PDBQT preparation"
            continue

        total_confs += len(rigid_pdbqts)
        (
            success,
            poses,
            state_best,
            _exec_ms,
            gpu_used,
            conf_idx,
            error,
        ) = run_rigid_batch_docking(
            receptor_pdbqt=receptor_pdbqt,
            ligand_pdbqts=rigid_pdbqts,
            center=center,
            size=size,
            exhaustiveness=exhaustiveness,
            num_modes=1,
            energy_range=energy_range,
            flex_pdbqt=flex_pdbqt,
            scoring=scoring,
            hydrate=hydrate,
            seed=seed,
            search_mode=search_mode,
        )
        any_gpu_used = any_gpu_used or gpu_used
        if not success or not poses or state_best is None:
            last_error = error or "Rigid ensemble docking returned no poses"
            continue

        if best_affinity is None or state_best < best_affinity:
            p = poses[0]
            best_affinity = state_best
            best_conf_idx = conf_idx
            best_pose_dict = {
                "rank": 1,
                "affinity": p.affinity,
                "rmsd_lb": p.rmsd_lb,
                "rmsd_ub": p.rmsd_ub,
                "pdbqt": p.pdbqt,
                "flex_pdbqt": p.flex_pdbqt,
                "retained_waters": list(p.retained_waters),
                "displaced_waters_count": int(p.displaced_waters_count),
                "docked_smiles": state["smiles"],
                "formal_charge": state["formal_charge"],
                "_state_sdf": state["sdf"],
            }

    total_ms = int((time.time() - start_time) * 1000)
    if best_pose_dict is None or best_affinity is None:
        return {
            **_error_response(
                f"Rigid ensemble docking failed: {last_error or 'no poses produced'}",
                start_time,
                gpu_used=any_gpu_used,
            ),
            "_diagnostics": diagnostics,
        }

    return {
        "success": True,
        "gpu_accelerated": any_gpu_used,
        "execution_time_ms": total_ms,
        "poses": [best_pose_dict],
        "best_affinity": best_affinity,
        "docking_mode": "rigid_ensemble",
        "conformers_generated": total_confs,
        "best_conformer_idx": best_conf_idx,
        "rotatable_bonds": rot_bonds,
        "error": None,
        "_diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #


def _error_response(
    message: str,
    start_time: float,
    gpu_used: bool = False,
) -> dict:
    total_ms = int((time.time() - start_time) * 1000)
    logger.error(f"Auto-dock error: {message}")
    return {
        "success": False,
        "gpu_accelerated": gpu_used,
        "execution_time_ms": total_ms,
        "poses": [],
        "best_affinity": None,
        "docking_mode": "unknown",
        "conformers_generated": 0,
        "best_conformer_idx": 0,
        "rotatable_bonds": None,
        "error": message,
    }


def run_library_dock(
    receptor_pdb: str,
    ligands: list,
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    exhaustiveness: int = 32,
    num_modes: int = 1,
    energy_range: float = 3.0,
    remove_water: bool = False,
    remove_heteroatoms: bool = True,
    timeout: int = 3600,
    *,
    ph: float = 7.4,
    ionize: bool = True,
    enumerate_states: bool = False,
    max_states: int = 4,
    seed: int = DEFAULT_SEED,
    scoring: str = "vina",
    hydrate: bool = False,
    flex_residues: Optional[Sequence[str]] = None,
    search_mode: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """Dock a library of ligands into one receptor, preparing the receptor once.

    Each entry in ``ligands`` supplies ``{"name": str, "sdf": str}`` and/or
    ``{"name": str, "smiles": str}``. When SMILES are supplied directly, 3D
    conformers are embedded with deterministic ``sha256(canonical_smiles)``
    seeding so paired receptors (e.g. PGK2 vs PGK1) start from identical
    conformers.
    """
    start_time = time.time()
    effective_scoring = "ad4" if hydrate else scoring
    requested_flex = list(flex_residues or [])

    if not ligands:
        return _error_response("No ligands were given", start_time)

    flex_pdbqt: Optional[str] = None
    normalized_flex: list[str] = []
    if requested_flex:
        if is_pdbqt(receptor_pdb):
            return _error_response(
                "flex_residues requires raw PDB receptor input so Meeko Polymer "
                "can split the flexible side chains from the rigid receptor.",
                start_time,
            )
        try:
            normalized_flex = [normalize_flex_residue(r) for r in requested_flex]
        except ValueError as exc:
            return _error_response(str(exc), start_time)
        receptor_pdbqt, flex_pdbqt, _n_atoms, receptor_error = prepare_receptor_flex(
            receptor_pdb,
            normalized_flex,
            remove_water=remove_water,
            remove_heteroatoms=remove_heteroatoms,
            ph=ph,
        )
        if receptor_error or not receptor_pdbqt or not flex_pdbqt:
            return _error_response(
                f"Flexible receptor preparation failed: {receptor_error or 'empty PDBQT'}",
                start_time,
            )
    elif is_pdbqt(receptor_pdb):
        try:
            validate_pdbqt_receptor(receptor_pdb)
        except PDBQTValidationError as e:
            return _error_response(
                f"Pre-prepared PDBQT validation failed: {e}", start_time
            )
        receptor_pdbqt = receptor_pdb
    else:
        receptor_pdbqt, _n_atoms, receptor_error = prepare_receptor(
            receptor_pdb,
            remove_water=remove_water,
            remove_heteroatoms=remove_heteroatoms,
            ph=ph,
        )
        if receptor_error:
            return _error_response(
                f"Receptor preparation failed: {receptor_error}", start_time
            )
        if not receptor_pdbqt:
            return _error_response(
                "Receptor preparation returned empty PDBQT", start_time
            )

    prepared: list[Tuple[str, str]] = []
    # Map synthetic batch key -> (original compound name, state dict)
    key_to_meta: dict[str, Tuple[str, dict]] = {}
    errors: dict[str, str] = {}
    for entry in ligands:
        if cancel_event is not None and cancel_event.is_set():
            return _error_response("Docking cancelled (client disconnected)", start_time)
        name = str(entry.get("name") or "").strip()
        sdf = (entry.get("sdf") or "").strip() or None
        smi = (entry.get("smiles") or "").strip() or None
        if not name:
            continue
        if not sdf and not smi:
            errors[name] = "no SDF or SMILES content"
            continue
        states, err = prepare_ligand_states(
            sdf_content=sdf,
            smiles=smi,
            add_hydrogens=True,
            ph=ph,
            ionize=ionize,
            enumerate_states=enumerate_states,
            max_states=max_states,
            seed=seed,
            hydrate=hydrate,
            preserve_pose=False,
        )
        if err or not states:
            errors[name] = f"ligand preparation failed: {err or 'empty PDBQT'}"
            continue
        for s_idx, state in enumerate(states):
            batch_key = name if len(states) == 1 else f"{name}__state_{s_idx}"
            prepared.append((batch_key, state["pdbqt"]))
            key_to_meta[batch_key] = (name, state)

    if not prepared:
        return _error_response(
            "No ligand could be prepared. "
            + "; ".join(f"{k}: {v}" for k, v in list(errors.items())[:3]),
            start_time,
        )

    poses_by_key, dock_errors, _ms, gpu_used = run_library_batch_docking(
        receptor_pdbqt=receptor_pdbqt,
        ligands=prepared,
        center=center,
        size=size,
        exhaustiveness=exhaustiveness,
        num_modes=num_modes,
        energy_range=energy_range,
        timeout=timeout,
        flex_pdbqt=flex_pdbqt,
        scoring=effective_scoring,
        hydrate=hydrate,
        seed=seed,
        search_mode=search_mode,
        cancel_event=cancel_event,
    )

    # Collapse multi-state results back onto each compound name, keeping best poses.
    merged_by_name: dict[str, list[dict]] = {}
    rot_bonds_by_name: dict[str, Optional[int]] = {}
    for batch_key, poses in poses_by_key.items():
        orig_name, state = key_to_meta[batch_key]
        rot_bonds_by_name[orig_name] = state["num_rotatable_bonds"]
        for p in poses:
            pose_dict = p.model_dump()
            pose_dict["docked_smiles"] = state["smiles"]
            pose_dict["formal_charge"] = state["formal_charge"]
            pose_dict["_state_sdf"] = state["sdf"]
            merged_by_name.setdefault(orig_name, []).append(pose_dict)

    for batch_key, err_msg in dock_errors.items():
        orig_name = key_to_meta[batch_key][0] if batch_key in key_to_meta else batch_key
        if orig_name not in merged_by_name:
            errors.setdefault(orig_name, err_msg)

    results = []
    for name, pose_dicts in merged_by_name.items():
        pose_dicts.sort(key=lambda d: d["affinity"])
        trimmed = pose_dicts[:num_modes]
        for idx, d in enumerate(trimmed, start=1):
            d["rank"] = idx
        payload = add_pose_sdfs({"poses": trimmed}, "")
        best_pose = payload["poses"][0] if payload["poses"] else None
        results.append({
            "name": name,
            "poses": payload["poses"],
            "best_affinity": best_pose["affinity"] if best_pose else None,
            "rotatable_bonds": rot_bonds_by_name.get(name),
            "docked_smiles": best_pose.get("docked_smiles") if best_pose else None,
            "formal_charge": best_pose.get("formal_charge") if best_pose else None,
        })
    results.sort(key=lambda row: (row["best_affinity"] is None, row["best_affinity"]))

    return {
        "success": True,
        "results": results,
        "errors": [{"name": k, "error": v} for k, v in sorted(errors.items())],
        "docked": len(results),
        "requested": len(ligands),
        "engine": "unidock" if gpu_used else "vina",
        "scoring_function": effective_scoring,
        "seed": int(seed) if (seed is not None and int(seed) > 0) else None,
        "search_mode": (search_mode or UNIDOCK_SEARCH_MODE) if gpu_used else None,
        "effective_exhaustiveness": None if gpu_used else int(exhaustiveness),
        "hydrated": bool(hydrate),
        "flex_residues": normalized_flex,
        "gpu_accelerated": gpu_used,
        "execution_time_ms": int((time.time() - start_time) * 1000),
        "docking_mode": "flexible",
    }
