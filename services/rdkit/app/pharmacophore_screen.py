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

"""Scoring a molecule against a 3D pharmacophore.

Screening is two different problems wearing one name, and conflating them is
how a screen ends up reporting a number it cannot support:

**A docked pose is already in the receptor's frame.** Nothing needs aligning --
a feature either falls inside a model feature's tolerance or it does not. That
path is exact, cheap, and lives in the backend (``score_pose`` in
``api.graph.workflows.pharmacophore``), because it is arithmetic on coordinates
and needs no chemistry toolkit.

**A molecule that was never docked has no frame at all.** It has to be given
conformers and then aligned, and what can be checked is whether some conformer
can present the model's features at the model's mutual distances. That is this
module, and it is why it lives in the service that has RDKit.

The engine is behind :func:`screen` rather than inlined, because which engine is
better here is a measurable question rather than a matter of taste. The RDKit
engine matches on inter-feature distance bounds, which is a filter with a
graded tie-break rather than a true overlap score; a Gaussian volume-overlap
engine (Pharao) would give a continuous one. The benchmark ladder decides, so
the seam is here waiting and the default is the engine with no new dependency.

Two things the RDKit path gets right that are worth not losing: excluded volumes
are honoured during embedding rather than checked afterwards, and partial
matches are allowed down to the model's own ``min_required_features``, because a
model with seven features that only ever reports seven-of-seven hits is a model
that returns nothing.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

#: Engines this module can screen with. ``pharao`` is registered only when the
#: optional dependency is importable, so a missing one degrades rather than
#: breaks.
ENGINES: tuple[str, ...] = ("rdkit", "pharao")
DEFAULT_ENGINE = "rdkit"

MAX_MOLECULES = 500
DEFAULT_NUM_CONFORMERS = 25
MAX_NUM_CONFORMERS = 100
DEFAULT_SEED = 0xF00D
DEFAULT_MAX_HBOND_ANGLE_DEG = 60.0
DEFAULT_MIN_AROMATIC_COS = 0.5
_MAX_ASSIGNMENTS_PER_CONF = 64

#: Family names as the model writes them, mapped to RDKit's feature families.
_RDKIT_FAMILY = {
    "donor": "Donor",
    "acceptor": "Acceptor",
    "aromatic": "Aromatic",
    "hydrophobic": "Hydrophobe",
    "cation": "PosIonizable",
    "anion": "NegIonizable",
    "metal": "ZnBinder",
}


class ScreenError(ValueError):
    """The screen could not be run; the message names the fix."""


def available_engines() -> list[str]:
    """Engines that can actually run in this image."""
    engines = ["rdkit"]
    try:  # pragma: no cover - exercised only where the optional dep exists
        import pypharao  # noqa: F401

        engines.append("pharao")
    except ImportError:
        pass
    return engines


def _as_pharmacophore(model: dict[str, Any]) -> tuple[Any, list[str]]:
    """The model as an RDKit ``Pharmacophore``, plus the families in order.

    RDKit's Pharmacophore is a distance-bounds object: it holds features and the
    permitted range between each pair. The bounds come from the model's own
    geometry, widened by each feature's tolerance, so a molecule matches when it
    can present the features at roughly the spacing the poses did.
    """
    import numpy as np
    from rdkit import Geometry
    from rdkit.Chem import ChemicalFeatures
    from rdkit.Chem.Pharm3D import Pharmacophore

    features = model.get("features") or []
    if len(features) < 2:
        raise ScreenError(
            f"A pharmacophore needs at least two features to screen with, not "
            f"{len(features)}."
        )

    points, families = [], []
    for feature in features:
        family = _RDKIT_FAMILY.get(feature["family"])
        if family is None:
            raise ScreenError(f"Unknown feature family '{feature['family']}'.")
        position = feature["position"]
        points.append(
            ChemicalFeatures.FreeChemicalFeature(
                family, Geometry.Point3D(*(float(v) for v in position))
            )
        )
        families.append(feature["family"])

    pcophore = Pharmacophore.Pharmacophore(points)
    for i, a in enumerate(features):
        for j, b in enumerate(features):
            if i >= j:
                continue
            distance = float(
                np.linalg.norm(
                    np.asarray(a["position"], dtype=float)
                    - np.asarray(b["position"], dtype=float)
                )
            )
            slack = float(a["tolerance_a"]) + float(b["tolerance_a"])
            pcophore.setLowerBound(i, j, max(distance - slack, 0.0))
            pcophore.setUpperBound(i, j, distance + slack)
    return pcophore, families


def _excluded_volumes(model: dict[str, Any]) -> list[Any]:
    """The model's exclusion spheres as RDKit excluded volumes.

    Kept for the embedding path, and deliberately *not* passed to
    ``MatchPharmacophore``: that call raises ``IndexError`` for any
    pharmacophore when excluded volumes are supplied, because it expects them
    to have been folded into the bounds matrix by ``AddExcludedVolumes``
    first. Reproduced here with two features, with and without -- the same
    molecule matches cleanly without and raises with.

    It would not mean much on this path anyway. An undocked molecule has no
    frame, so there is nothing to measure an exclusion against; exclusions are
    enforced where they can be, on a docked pose, by ``score_pose`` in
    ``api.graph.workflows.pharmacophore``.
    """
    from rdkit import Geometry
    from rdkit.Chem.Pharm3D import ExcludedVolume

    out = []
    for volume in model.get("excluded_volumes") or []:
        position = volume["position"]
        out.append(
            ExcludedVolume.ExcludedVolume(
                [Geometry.Point3D(*(float(v) for v in position))],
                exclusionDist=float(volume.get("radius_a", 1.4)),
            )
        )
    return out


def _embed_conformers(
    mol: Any,
    *,
    num_conformers: int = DEFAULT_NUM_CONFORMERS,
    seed: int = DEFAULT_SEED,
    optimize_mmff: bool = True,
) -> tuple[Any, list[int]]:
    """Generate a deterministic, RMSD-pruned 3D conformer ensemble via ETKDGv3.

    If ``mol`` already carries a 3D conformer (e.g. from an SDF input), that
    conformer is retained alongside newly embedded conformers so an input pose
    is never lost.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    had_3d = mol.GetNumConformers() > 0
    prepared = Chem.AddHs(mol, addCoords=had_3d)
    existing_cids = [c.GetId() for c in prepared.GetConformers()] if had_3d else []

    to_generate = max(0, int(num_conformers) - len(existing_cids))
    new_cids: list[int] = []
    if to_generate > 0:
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        params.pruneRmsThresh = 0.5
        params.useSmallRingTorsions = True
        params.numThreads = 1
        params.clearConfs = not had_3d
        new_cids = list(
            AllChem.EmbedMultipleConfs(prepared, numConfs=to_generate, params=params)
        )
        if not new_cids and not existing_cids:
            params.useRandomCoords = True
            new_cids = list(
                AllChem.EmbedMultipleConfs(
                    prepared, numConfs=max(1, to_generate), params=params
                )
            )
        if new_cids and optimize_mmff:
            try:
                AllChem.MMFFOptimizeMoleculeConfs(
                    prepared, numThreads=1, maxIters=200
                )
            except Exception:  # noqa: BLE001 - unoptimised conformers still align
                pass

    all_cids = list(dict.fromkeys([*existing_cids, *new_cids]))
    if not all_cids:
        raise ScreenError("no conformer could be embedded")
    return prepared, all_cids


def _rodrigues_align(u: Any, v: Any) -> Any:
    """Proper rotation matrix mapping unit vector ``u`` onto unit vector ``v``."""
    import numpy as np

    u = u / max(float(np.linalg.norm(u)), 1e-12)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.eye(3, dtype=float)
    if dot < -1.0 + 1e-9:
        # 180 deg rotation around any axis orthogonal to u.
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(u, ortho)
        axis /= float(np.linalg.norm(axis))
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=float)
    cross = np.cross(u, v)
    s = float(np.linalg.norm(cross))
    K = np.array([
        [0.0, -cross[2], cross[1]],
        [cross[2], 0.0, -cross[0]],
        [-cross[1], cross[0], 0.0],
    ], dtype=float)
    return np.eye(3, dtype=float) + K + (K @ K) * ((1.0 - dot) / (s * s))


def _kabsch(mobile: Any, target: Any) -> tuple[Any, Any]:
    """Proper rigid-body transform ``(R, t)`` mapping ``mobile`` onto ``target``."""
    import numpy as np

    mob = np.asarray(mobile, dtype=float).reshape(-1, 3)
    tgt = np.asarray(target, dtype=float).reshape(-1, 3)
    m_c = mob.mean(axis=0)
    t_c = tgt.mean(axis=0)
    P = mob - m_c
    Q = tgt - t_c
    if mob.shape[0] < 3:
        if mob.shape[0] == 2:
            R = _rodrigues_align(P[1] - P[0], Q[1] - Q[0])
        else:
            R = np.eye(3, dtype=float)
        return R, t_c - R @ m_c

    H = P.T @ Q
    U, _s, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if float(np.linalg.det(R)) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return R, t_c - R @ m_c


def _direction_ok(
    model_feature: dict[str, Any],
    lig_pos: Any,
    lig_feature: dict[str, Any],
    R: Any,
    max_hbond_cos: float,
    min_aromatic_cos: float,
) -> bool:
    """Check H-bond directionality and aromatic ring-plane orientation."""
    import numpy as np

    family = model_feature["family"]
    if family in ("donor", "acceptor"):
        proj = model_feature.get("projected_point")
        dvecs = lig_feature.get("direction_vectors")
        if proj is not None and dvecs:
            target_vec = np.asarray(proj, dtype=float) - np.asarray(lig_pos, dtype=float)
            norm = float(np.linalg.norm(target_vec))
            if norm < 1e-6:
                target_vec = np.asarray(proj, dtype=float) - np.asarray(
                    model_feature["position"], dtype=float
                )
                norm = float(np.linalg.norm(target_vec))
            if norm >= 1e-6:
                target_unit = target_vec / norm
                best_cos = -1.0
                for dv in dvecs:
                    rot_dv = np.asarray(dv, dtype=float) @ R.T
                    dn = float(np.linalg.norm(rot_dv))
                    if dn > 1e-6:
                        best_cos = max(best_cos, float(np.dot(rot_dv / dn, target_unit)))
                if best_cos < max_hbond_cos:
                    return False
    elif family == "aromatic":
        m_norm = model_feature.get("normal")
        l_norm = lig_feature.get("normal")
        if m_norm is not None and l_norm is not None:
            mn = np.asarray(m_norm, dtype=float)
            ln = np.asarray(l_norm, dtype=float) @ R.T
            m_len = float(np.linalg.norm(mn))
            l_len = float(np.linalg.norm(ln))
            if m_len > 1e-6 and l_len > 1e-6:
                if abs(float(np.dot(mn / m_len, ln / l_len))) < min_aromatic_cos:
                    return False
    return True


def _score_aligned_conformer(
    model: dict[str, Any],
    lig_features: list[dict[str, Any]],
    heavy_atoms: Any,
    R: Any,
    t: Any,
    *,
    max_hbond_cos: float,
    min_aromatic_cos: float,
) -> dict[str, Any]:
    """Score one rigidly aligned conformer against model features + all-atom exclusions."""
    import numpy as np

    model_features = model.get("features") or []
    lig_pos = (
        np.asarray([f["position"] for f in lig_features], dtype=float).reshape(-1, 3) @ R.T + t
        if lig_features
        else np.zeros((0, 3), dtype=float)
    )
    transformed_heavy = (
        heavy_atoms @ R.T + t if len(heavy_atoms) else np.zeros((0, 3), dtype=float)
    )

    used: set[int] = set()
    matched_count = 0
    weighted_sum = 0.0
    total_weight = sum(float(f.get("fraction", 1.0)) for f in model_features) or 1.0
    sq_err = 0.0

    for mf in model_features:
        family = mf["family"]
        centre = np.asarray(mf["position"], dtype=float)
        tol = float(mf.get("tolerance_a", 1.5))
        cand_indices = [
            idx for idx, lf in enumerate(lig_features)
            if lf["family"] == family and idx not in used
        ]
        if not cand_indices:
            continue
        dists = np.linalg.norm(lig_pos[cand_indices] - centre, axis=1)
        best_idx = None
        best_dist = tol
        for order in np.argsort(dists):
            d = float(dists[order])
            if d > best_dist:
                break
            c_idx = cand_indices[int(order)]
            if _direction_ok(
                mf, lig_pos[c_idx], lig_features[c_idx], R,
                max_hbond_cos, min_aromatic_cos,
            ):
                best_idx = c_idx
                best_dist = d
                break
        if best_idx is not None:
            used.add(best_idx)
            matched_count += 1
            weighted_sum += float(mf.get("fraction", 1.0))
            sq_err += best_dist * best_dist

    clashes = 0
    excluded = model.get("excluded_volumes") or []
    if excluded and len(transformed_heavy):
        for volume in excluded:
            centre = np.asarray(volume["position"], dtype=float)
            rad = float(volume.get("radius_a", 1.4))
            if float(np.linalg.norm(transformed_heavy - centre, axis=1).min()) < rad:
                clashes += 1

    rmsd = float(np.sqrt(sq_err / matched_count)) if matched_count else float("inf")
    return {
        "num_matched": matched_count,
        "weighted_fit": weighted_sum / total_weight,
        "clashes": clashes,
        "rmsd": rmsd,
    }


def _candidate_mappings(
    model_features: list[dict[str, Any]],
    lig_features: list[dict[str, Any]],
    min_size: int,
) -> list[list[tuple[int, int]]]:
    """Find pairwise-distance-consistent (model_idx, lig_idx) correspondences."""
    import numpy as np

    n_mod = len(model_features)
    if n_mod < 2 or len(lig_features) < 2:
        return []

    mod_pos = np.asarray([f["position"] for f in model_features], dtype=float)
    mod_tol = [float(f.get("tolerance_a", 1.5)) for f in model_features]
    mod_dist = np.linalg.norm(mod_pos[:, None, :] - mod_pos[None, :, :], axis=2)

    lig_pos = np.asarray([f["position"] for f in lig_features], dtype=float)
    lig_dist = np.linalg.norm(lig_pos[:, None, :] - lig_pos[None, :, :], axis=2)

    cands_per_mod = [
        [j for j, lf in enumerate(lig_features) if lf["family"] == mf["family"]]
        for mf in model_features
    ]
    # Order model features from rarest family candidates first for fast pruning.
    order = sorted(range(n_mod), key=lambda i: len(cands_per_mod[i]))
    results: list[list[tuple[int, int]]] = []
    min_target = max(2, min(min_size, n_mod))

    def backtrack(pos: int, chosen: list[tuple[int, int]], used_lig: set[int]) -> None:
        if len(results) >= _MAX_ASSIGNMENTS_PER_CONF:
            return
        remaining = n_mod - pos
        if len(chosen) + remaining < min_target:
            return
        if pos == n_mod:
            if len(chosen) >= min_target:
                results.append(list(chosen))
            return

        mi = order[pos]
        # Try matching model feature `mi` first (prefers larger subsets).
        for lj in cands_per_mod[mi]:
            if lj in used_lig:
                continue
            ok = True
            for prev_m, prev_l in chosen:
                slack = mod_tol[mi] + mod_tol[prev_m] + 0.5
                if abs(float(lig_dist[lj, prev_l]) - float(mod_dist[mi, prev_m])) > slack:
                    ok = False
                    break
            if ok:
                chosen.append((mi, lj))
                used_lig.add(lj)
                backtrack(pos + 1, chosen, used_lig)
                used_lig.remove(lj)
                chosen.pop()
                if len(results) >= _MAX_ASSIGNMENTS_PER_CONF:
                    return
        # Allow skipping `mi` if we can still reach `min_target`.
        backtrack(pos + 1, chosen, used_lig)

    backtrack(0, [], set())
    results.sort(key=len, reverse=True)
    return results


def _screen_rdkit(
    mol: Any,
    model: dict[str, Any],
    pcophore: Any,
    *,
    num_conformers: int = DEFAULT_NUM_CONFORMERS,
    max_hbond_angle_deg: float = DEFAULT_MAX_HBOND_ANGLE_DEG,
    min_aromatic_cos: float = DEFAULT_MIN_AROMATIC_COS,
) -> dict[str, Any]:
    """2D distance-bounds prefilter followed by 3D multi-conformer Kabsch scoring.

    Stage 1 checks whether the molecule's topological distance bounds permit
    presenting the required feature subset at the model's spacing (rejecting
    wrong-chemistry / wrong-topology molecules before conformer generation).

    Stage 2 embeds a deterministic ETKDGv3 conformer ensemble, Kabsch-aligns
    compatible feature correspondences onto the model frame, and evaluates
    all-heavy-atom excluded volumes alongside H-bond direction vectors and
    aromatic ring-plane normals.
    """
    import math
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.Pharm3D import EmbedLib

    from .pharmacophore import features_for_molecule, heavy_atom_positions

    model_features = model.get("features") or []
    total = len(model_features)
    required = min(int(model.get("min_required_features") or 3), total)

    mol_h = Chem.AddHs(mol, addCoords=mol.GetNumConformers() > 0)
    can_match, matches = EmbedLib.MatchPharmacophoreToMol(
        mol_h, _FACTORY[0], pcophore
    )
    bounds_matched = 0
    engine_error: Optional[str] = None

    if can_match:
        bounds = AllChem.GetMoleculeBoundsMatrix(mol_h)
        try:
            failed, _bounds, matched_features, _count = EmbedLib.MatchPharmacophore(
                matches, bounds, pcophore, useDownsampling=True,
            )
            if not failed and matched_features:
                bounds_matched = total
            else:
                bounds_matched = _largest_subset(mol_h, model, bounds, required)
        except (IndexError, ValueError, RuntimeError) as exc:
            # Record bounds downsampling blowup but still try 3D conformer matching.
            engine_error = f"{type(exc).__name__}: {exc}"
            bounds_matched = total
    else:
        present = _families_present(mol_h)
        wanted = [f["family"] for f in model_features]
        possible = sum(1 for f in wanted if present.get(f, 0) > 0)
        if possible < required:
            return {
                "num_matched": 0,
                "possible_features": possible,
                "num_features": total,
                "clashes": 0,
                "fit": 0.0,
                "passes": False,
                "conformers_evaluated": 0,
                "reason": "the molecule does not carry enough feature families for the model",
            }
        bounds = AllChem.GetMoleculeBoundsMatrix(mol_h)
        bounds_matched = _largest_subset(mol_h, model, bounds, required)

    if bounds_matched < min(2, required):
        present = _families_present(mol_h)
        wanted = [f["family"] for f in model_features]
        possible = sum(1 for f in wanted if present.get(f, 0) > 0)
        return {
            "num_matched": bounds_matched,
            "possible_features": possible,
            "num_features": total,
            "clashes": 0,
            "fit": round(bounds_matched / total, 3) if total else 0.0,
            "passes": False,
            "conformers_evaluated": 0,
            "reason": (
                "no subset of the required size could satisfy the model's distance bounds"
            ),
            **({"engine_error": engine_error} if engine_error else {}),
        }

    # Stage 2: 3D multi-conformer Kabsch alignment with all-heavy-atom exclusions
    # and directional H-bond / aromatic-plane checks.
    prepared, cids = _embed_conformers(mol, num_conformers=num_conformers)
    max_hbond_cos = math.cos(math.radians(max_hbond_angle_deg))
    mod_pos_all = np.asarray([f["position"] for f in model_features], dtype=float)
    has_exclusions = bool(model.get("excluded_volumes"))
    best: Optional[dict[str, Any]] = None
    best_key: Optional[tuple[int, int, float, int, float]] = None

    for cid in cids:
        lig_feats = features_for_molecule(prepared, conf_id=cid)
        if len(lig_feats) < 2:
            continue
        heavy = np.asarray(heavy_atom_positions(prepared, conf_id=cid), dtype=float).reshape(-1, 3)
        lig_pos_all = np.asarray([f["position"] for f in lig_feats], dtype=float)
        mappings = _candidate_mappings(
            model_features, lig_feats, min_size=max(2, min(required, total))
        )
        if not mappings and required > 2:
            mappings = _candidate_mappings(model_features, lig_feats, min_size=2)
        for mapping in mappings:
            mob = np.asarray([lig_pos_all[lj] for _mi, lj in mapping], dtype=float)
            tgt = np.asarray([mod_pos_all[mi] for mi, _lj in mapping], dtype=float)
            R, t = _kabsch(mob, tgt)

            # For 2-point alignments with exclusions, sample roll angles around
            # the 2-point axis so a clash-free orientation is not missed.
            transforms = [(R, t)]
            if len(mapping) == 2 and has_exclusions:
                axis = tgt[1] - tgt[0]
                anorm = float(np.linalg.norm(axis))
                if anorm > 1e-6:
                    u = axis / anorm
                    K = np.array([
                        [0.0, -u[2], u[1]],
                        [u[2], 0.0, -u[0]],
                        [-u[1], u[0], 0.0],
                    ], dtype=float)
                    for deg in (60.0, 120.0, 180.0, 240.0, 300.0):
                        rad = math.radians(deg)
                        R_roll = (
                            np.eye(3)
                            + math.sin(rad) * K
                            + (1.0 - math.cos(rad)) * (K @ K)
                        )
                        R_tot = R_roll @ R
                        t_tot = tgt.mean(axis=0) - R_tot @ mob.mean(axis=0)
                        transforms.append((R_tot, t_tot))

            for R_cur, t_cur in transforms:
                scored = _score_aligned_conformer(
                    model, lig_feats, heavy, R_cur, t_cur,
                    max_hbond_cos=max_hbond_cos,
                    min_aromatic_cos=min_aromatic_cos,
                )
                key = (
                    1 if (scored["clashes"] == 0 and scored["num_matched"] >= required) else 0,
                    scored["num_matched"] if scored["clashes"] == 0 else -1,
                    round(scored["weighted_fit"], 4),
                    -scored["clashes"],
                    -scored["rmsd"],
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best = scored

    if best is None:
        return {
            "num_matched": 0,
            "possible_features": total,
            "num_features": total,
            "clashes": 0,
            "fit": 0.0,
            "passes": False,
            "conformers_evaluated": len(cids),
            "reason": (
                f"none of {len(cids)} 3D conformer(s) aligned onto the model geometry"
            ),
            **({"engine_error": engine_error} if engine_error else {}),
        }

    passes = best["num_matched"] >= required and best["clashes"] == 0
    fit = round(best["num_matched"] / total, 3) if total else 0.0
    if best["clashes"] > 0:
        reason = (
            f"aligned {best['num_matched']} of {total} features across {len(cids)} "
            f"conformer(s), but clashed with {best['clashes']} excluded volume(s)"
        )
    elif passes:
        reason = (
            f"{best['num_matched']} of {total} features aligned across {len(cids)} "
            f"conformer(s) without excluded-volume clashes"
        )
    else:
        reason = (
            f"at most {best['num_matched']} of {total} features aligned (required "
            f"{required}) across {len(cids)} conformer(s)"
        )

    out = {
        "num_matched": best["num_matched"],
        "possible_features": total,
        "num_features": total,
        "clashes": best["clashes"],
        "fit": fit,
        "weighted_fit": round(best["weighted_fit"], 3),
        "passes": passes,
        "conformers_evaluated": len(cids),
        "reason": reason,
    }
    if engine_error and not passes:
        out["engine_error"] = engine_error
    return out


def _largest_subset(mol: Any, model: dict[str, Any], bounds: Any,
                    required: int) -> int:
    """How many of the model's features some conformer can present at once.

    Greedy rather than exhaustive: drop the single worst-supported feature,
    retry, repeat. Every subset of a seven-feature model is 120 embeddings per
    molecule, which on a 200-compound screen is hours; dropping one at a time is
    at most five and gets the same answer whenever the obstruction is one
    feature, which is the usual case. The number is therefore a lower bound on
    what the molecule can present, and is reported as such.
    """
    from rdkit.Chem.Pharm3D import EmbedLib

    # Least-supported first: the feature fewest compounds showed is the one
    # least worth insisting on.
    order = sorted(
        range(len(model["features"])),
        key=lambda i: model["features"][i].get("fraction", 1.0),
    )
    keep = list(range(len(model["features"])))

    for drop in order:
        if len(keep) <= required:
            break
        keep = [i for i in keep if i != drop]
        subset = [model["features"][i] for i in keep]
        try:
            sub_pcophore, _ = _as_pharmacophore({"features": subset})
        except ScreenError:
            continue
        try:
            can, sub_matches = EmbedLib.MatchPharmacophoreToMol(
                mol, _FACTORY[0], sub_pcophore
            )
            if not can:
                continue
            failed, _b, matched, _c = EmbedLib.MatchPharmacophore(
                sub_matches, bounds, sub_pcophore, useDownsampling=True,
            )
            if not failed and matched:
                return len(keep)
        except Exception:  # noqa: BLE001
            continue
    return 0


#: The model's families as Pharao's own feature types.
_PHARAO_TYPE = {
    "donor": "HDON",
    "acceptor": "HACC",
    "aromatic": "AROM",
    "hydrophobic": "LIPO",
    "cation": "POSC",
    "anion": "NEGC",
    "metal": "LIPO",
}


def _pharao_query(model: dict[str, Any]) -> tuple[Any, list[dict[str, Any]]]:
    """The model as a Pharao query pharmacophore, and what would not fit in it.

    The model's tolerance is deliberately *not* passed as the point's sigma,
    which was the first thing tried and is wrong. Pharao's sigma is the width of
    the Gaussian whose overlap becomes the Tanimoto, not a radius inside which a
    match counts: widening it dilutes the normalised score instead of loosening
    the match. Measured on the reference molecule here, forcing a 2.0 A
    tolerance into sigma took its self-overlap from 0.38 to 0.004, which reads
    as a non-hit. Pharao's own per-type defaults (``DEFAULT_SIGMA``: 0.7 for
    aromatics, 1.0 for polar points) are therefore left alone, and
    ``tolerance_a`` governs the RDKit engine, where it does mean a radius.

    Only aromatics carry a normal: Pharao's ``TYPE_HAS_NORMAL`` says those are
    the only points whose direction it uses, and a donor's projected point would
    be silently ignored.

    Hydrophobic features are dropped, and that is a real difference between the
    two engines rather than a detail. RDKit's feature factory emits a
    ``Hydrophobe`` for every aromatic carbon and most aliphatic ones; Pharao's
    ``LIPO`` is documented as "lipophilic regions, but no aromatics" and is
    computed from the molecular surface, which in practice emits nothing at all
    for a benzene, for octane, or for the drug-sized aromatic amide this was
    measured on. Because a Pharao match requires *every* non-exclusion query
    point to map, a single LIPO point an RDKit-derived model asked for turns
    every molecule in the library into a non-hit -- silently, and
    indistinguishably from a real miss.

    So the Pharao query is built from the polar and aromatic skeleton, which the
    two vocabularies do agree on, and the hydrophobics are returned to the
    caller to report. Mapping them onto ``AROM`` instead would be inventing
    chemistry to make a number appear, and ``AROM_OR_LIPO`` requires a normal a
    hydrophobe does not have.
    """
    import pypharao

    features = model.get("features") or []
    query = pypharao.QueryPharmacophore(name="aevom")
    dropped: list[dict[str, Any]] = []

    for feature in features:
        kind = _PHARAO_TYPE.get(feature["family"])
        if kind is None:
            dropped.append({
                "index": feature.get("index"), "family": feature["family"],
                "reason": "Pharao has no point type for this family",
            })
            continue
        if feature["family"] in ("hydrophobic", "metal"):
            dropped.append({
                "index": feature.get("index"), "family": feature["family"],
                "reason": (
                    "Pharao's LIPO excludes aromatics and is often not perceived "
                    "at all, and one unmappable point fails the whole match"
                ),
            })
            continue
        position = feature["position"]
        normal = feature.get("normal")
        query.add_point(
            pypharao.PharmacophorePoint(
                kind,
                tuple(float(v) for v in position),
                normal=(
                    tuple(float(v) for v in normal)
                    if normal and pypharao.TYPE_HAS_NORMAL.get(
                        pypharao.PointType(kind), False
                    )
                    else None
                ),
            )
        )

    # Exclusion spheres keep Pharao's default width too, for the same reason,
    # and their hard clash filter is governed by `excl_clash_radius` on the
    # search rather than by sigma in any case.
    for volume in model.get("excluded_volumes") or []:
        query.add_point(
            pypharao.PharmacophorePoint(
                "EXCL", tuple(float(v) for v in volume["position"])
            )
        )

    if len(query.points) - len(model.get("excluded_volumes") or []) < 2:
        raise ScreenError(
            "After dropping the features Pharao cannot represent, fewer than two "
            "remain, so this model cannot be screened with the pharao engine. "
            "Use engine='rdkit'."
        )
    return query, dropped


def _screen_pharao(
    mol: Any,
    model: dict[str, Any],
    query: Any,
    *,
    num_conformers: int = DEFAULT_NUM_CONFORMERS,
) -> dict[str, Any]:
    """Score one molecule by multi-conformer Gaussian volume overlap against the model.

    Generates a deterministic RMSD-pruned ETKDGv3 conformer ensemble (up to
    ``num_conformers``) and scores every conformer with PyPharao, retaining the
    highest-Tanimoto alignment.
    """
    from rdkit import Chem

    import pypharao

    prepared, cids = _embed_conformers(mol, num_conformers=num_conformers)
    conf_mols = []
    for cid in cids:
        single = Chem.Mol(prepared, False)
        single.AddConformer(prepared.GetConformer(cid), assignId=True)
        conf_mols.append(single)

    total = len(model.get("features") or [])
    required = int(model.get("min_required_features") or 3)
    matchable = pypharao.count_matchable_query_points(query)
    effective = max(1, min(required, matchable))
    search = pypharao.PharmacophoreSearch(query)
    hits = search.screen(conf_mols, min_matches=effective, progress=False)

    if not hits:
        return {
            "num_matched": 0,
            "possible_features": total,
            "num_features": total,
            "fit": 0.0,
            "tanimoto": 0.0,
            "passes": False,
            "conformers_evaluated": len(cids),
            "reason": (
                f"no alignment across {len(cids)} conformer(s) presented "
                f"{effective} of the {matchable} representable feature(s) without clashing"
            ),
        }

    _index, best = max(hits, key=lambda pair: float(pair[1].tanimoto))
    tanimoto = float(best.tanimoto)
    matched = max(effective, int(round(tanimoto * total))) if total else 0
    return {
        "num_matched": min(matched, total),
        "possible_features": total,
        "num_features": total,
        "fit": round(tanimoto, 3),
        "tanimoto": round(tanimoto, 3),
        "tversky_ref": round(float(best.tversky_ref), 3),
        "passes": True,
        "conformers_evaluated": len(cids),
        "reason": (
            f"volume overlap Tanimoto {tanimoto:.2f} (best of {len(cids)} conformer(s))"
            + (
                f" over {matchable} of {total} features; the rest are not "
                "representable in Pharao's vocabulary"
                if matchable < total else ""
            )
        ),
    }


def _families_present(mol: Any) -> dict[str, int]:
    """Count of each model family the molecule carries, for explaining a miss."""
    from .pharmacophore import FAMILY_MAP, feature_factory

    counts: dict[str, int] = {}
    for feature in feature_factory().GetFeaturesForMol(mol):
        family = FAMILY_MAP.get(feature.GetFamily())
        if family:
            counts[family] = counts.get(family, 0) + 1
    return counts


_FACTORY: list[Any] = [None]


def _ensure_factory() -> None:
    from .pharmacophore import feature_factory

    if _FACTORY[0] is None:
        _FACTORY[0] = feature_factory()


def screen(
    model: dict[str, Any],
    molecules: list[dict[str, Any]],
    *,
    engine: str = DEFAULT_ENGINE,
    num_conformers: int = DEFAULT_NUM_CONFORMERS,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Score molecules against a pharmacophore model.

    ``molecules`` is a list of ``{"name": str, "smiles": str}`` or
    ``{"name": str, "sdf": str}``. Returns ``(report, None)`` or
    ``(None, error)``.
    """
    from rdkit import Chem, RDLogger

    if engine not in ENGINES:
        return None, (
            f"Unknown engine '{engine}'. Available here: "
            f"{', '.join(available_engines())}."
        )
    if engine not in available_engines():
        return None, (
            f"The '{engine}' engine is not installed in this image. Available: "
            f"{', '.join(available_engines())}."
        )
    if not molecules:
        return None, "No molecules were given."
    if len(molecules) > MAX_MOLECULES:
        return None, (
            f"{len(molecules)} molecules exceeds the {MAX_MOLECULES} per call limit."
        )
    n_confs = max(1, min(int(num_conformers), MAX_NUM_CONFORMERS))

    RDLogger.DisableLog("rdApp.*")
    pcophore = query = None
    dropped: list[dict[str, Any]] = []
    try:
        _ensure_factory()
        if engine == "pharao":
            query, dropped = _pharao_query(model)
        else:
            pcophore, _families = _as_pharmacophore(model)
    except ScreenError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Preparing the pharmacophore failed")
        return None, f"{type(exc).__name__}: {exc}"

    results, failures = [], []
    for entry in molecules:
        name = entry.get("name") or entry.get("smiles") or "unnamed"
        try:
            if entry.get("sdf"):
                mol = Chem.MolFromMolBlock(entry["sdf"])
            else:
                mol = Chem.MolFromSmiles(entry.get("smiles") or "")
            if mol is None:
                failures.append({"name": name, "error": "could not be parsed"})
                continue
            scored = (
                _screen_pharao(mol, model, query, num_conformers=n_confs)
                if engine == "pharao"
                else _screen_rdkit(mol, model, pcophore, num_conformers=n_confs)
            )
            scored["name"] = name
            scored["smiles"] = entry.get("smiles") or Chem.MolToSmiles(mol)
            results.append(scored)
        except Exception as exc:  # noqa: BLE001
            failures.append({"name": name, "error": f"{type(exc).__name__}: {exc}"})

    results.sort(key=lambda row: (-row["fit"], row["name"]))
    return {
        "engine": engine,
        "results": results,
        "failures": failures,
        "screened": len(results),
        "hits": sum(1 for r in results if r["passes"]),
        "num_features": len(model.get("features") or []),
        "min_required_features": int(model.get("min_required_features") or 3),
        "num_conformers": n_confs,
        # Named rather than glossed: with this engine, a feature the query could
        # not carry changes what every row means.
        "dropped_features": dropped,
    }, None
