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

"""The pharmacophore a set of docked poses agree on.

A structure-based 3D pharmacophore built from docking output rather than from
one co-crystal: cluster the typed features of many posed ligands, keep the ones
most of them share, and record where each sits and how tightly. The sibling of
:mod:`.crystal_waters`, which answers the same shape of question about water.

Six decisions, each of which could have gone another way and three of which the
first draft got wrong:

**Support is counted per compound, not per pose.** A floppy DEL compound
returning twenty poses would otherwise outvote nineteen rigid ones, and the
claim being made is "most *ligands* engage this", not "most *poses* do". Each
compound contributes at most one vote per cluster.

**Features are directional where the chemistry is.** A donor or acceptor
carries a projected point at the atom its hydrogen bond actually reaches, taken
from the receptor rather than guessed from the ligand -- the approximation
Pharmer documents is forced on a tool that only sees the ligand, and this one
sees both. An aromatic carries its ring-plane normal. A feature with no partner
found records ``None`` rather than an invented direction.

**Excluded volumes are part of the model.** A pharmacophore without them
proposes ligands that clash, and in a hydrated receptor the waters are where
the point bites: a conserved water that no pose displaces is a region a ligand
cannot occupy, which is the hydration-site pharmacophore idea. A water some
pose *does* displace is recorded as displaceable and is not an exclusion,
because being displaceable is the interesting thing about it.

**The model is reduced, not dumped.** Every feature above a support threshold
is too many; the literature's models run to about five, and an over-specified
pharmacophore rejects real actives. Features are ranked by support, then by
tightness, and ``max_features`` of them survive -- but what was dropped is
always reported, because a silently truncated model is one that cannot be
argued with.

**Tolerance is derived but bounded.** A cluster's own spread is the honest
radius, and the accepted band is 1-2 A: below it the model rejects the
conformer noise docking itself introduces, above it the model matches anything.
So the spread is clamped into that band, and the raw spread is kept beside it
because spread is itself a finding -- a tight cloud in a pocket where the
paralog's is loose is exactly what a selective sub-pocket looks like.

**The model carries its frame.** Two models built from two crystals have
coordinates 25 A apart, and comparing them point to point without superposing
returns a confident number about nothing. So a model records the receptor it
was built in and a fingerprint of that receptor's pocket backbone, and
:func:`compare` refuses rather than guesses.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .crystal_waters import FIT_RADIUS_A, match, pocket_superposition
from .pocket import PocketError, residue_label

#: Feature families, in the order a report lists them. Must match the rdkit
#: service's vocabulary in ``services/rdkit/app/pharmacophore.py``.
FAMILIES: tuple[str, ...] = (
    "donor",
    "acceptor",
    "aromatic",
    "hydrophobic",
    "cation",
    "anion",
    "metal",
)

#: Two features of the same family are the same feature within this, once the
#: poses are in one frame. Wider than the 1.0 A used for waters: a water is a
#: point refined against density, a feature is a group's centroid across
#: different molecules, and the same hydrophobic contact made by a phenyl and
#: by a cyclohexyl lands further apart than two copies of one water.
MATCH_A = 1.5

#: The accepted tolerance band for a pharmacophore feature. Below it the model
#: rejects docking's own conformer noise; above it the model matches anything.
MIN_TOLERANCE_A = 1.0
MAX_TOLERANCE_A = 2.0

#: Fraction of compounds that must show a feature for it to be in the model.
DEFAULT_MIN_SUPPORT = 0.5

#: How many features a model keeps. Published selective models run to about
#: five; past seven a model is over-specified and rejects real actives.
DEFAULT_MAX_FEATURES = 7

#: A screen requires at least this many of the model's features. The floor
#: LigandScout uses, and below three the geometry is a distance, not a shape.
DEFAULT_MIN_REQUIRED = 3

#: A receptor heavy atom this close to a feature would clash with a ligand atom
#: placed there, so it becomes an excluded volume.
EXCLUSION_RADIUS_A = 5.0

#: A pose atom this close to a water has displaced it.
WATER_DISPLACED_A = 2.0

#: Hydrogen bond, heavy atom to heavy atom, for finding a feature's partner.
PARTNER_A = 3.5


class PharmacophoreError(PocketError):
    """The model could not be built or compared; the message names the fix."""


@dataclass
class PoseFeatures:
    """One pose's features, heavy-atom coordinates, and which compound produced it."""

    compound: str
    label: str
    features: list[dict[str, Any]] = field(default_factory=list)
    # PLIP's class fingerprint keys mapped to the ligand-side contact point,
    # used to give a donor or acceptor its direction.
    contact_points: dict[str, list[float]] = field(default_factory=dict)
    # The same keys mapped to the protein-side coordinate, which is where a
    # projected point belongs.
    partner_points: dict[str, list[float]] = field(default_factory=dict)
    # All heavy-atom 3D coordinates of the posed ligand, used for accurate
    # water-displacement and excluded-volume clash checks.
    heavy_atoms: list[list[float]] = field(default_factory=list)


@dataclass
class FeatureCluster:
    """One consensus feature and the poses that voted for it."""

    family: str
    position: np.ndarray
    members: dict[str, list[np.ndarray]] = field(default_factory=dict)
    normals: list[np.ndarray] = field(default_factory=list)
    partners: list[np.ndarray] = field(default_factory=list)
    types: list[str] = field(default_factory=list)

    @property
    def support(self) -> int:
        """Number of *compounds* showing this feature."""
        return len(self.members)

    def refresh(self) -> None:
        points = [p for group in self.members.values() for p in group]
        if points:
            self.position = np.mean(points, axis=0)

    def spread(self) -> float:
        """Furthest a member sits from the consensus position."""
        points = [p for group in self.members.values() for p in group]
        if len(points) < 2:
            return 0.0
        return float(max(np.linalg.norm(p - self.position) for p in points))

    def anisotropy(self) -> Optional[list[float]]:
        """Per-axis spread in the cluster's own principal frame.

        A point cloud is not always a ball: a flexible tail traces a banana,
        and one radius reports that as a wide sphere. The three singular values
        say which it was.
        """
        points = np.array(
            [p for group in self.members.values() for p in group], dtype=float
        )
        if points.shape[0] < 3:
            return None
        centred = points - points.mean(axis=0)
        try:
            singular = np.linalg.svd(centred, compute_uv=False)
        except np.linalg.LinAlgError:
            return None
        scale = float(np.sqrt(max(points.shape[0] - 1, 1)))
        return [round(float(v) / scale, 3) for v in singular]


def frame_fingerprint(model: Any, chain: str, center: np.ndarray,
                      radius: float = FIT_RADIUS_A) -> str:
    """A short digest of the pocket backbone a model's coordinates live in.

    Two models agree on a frame when they were built in the same receptor. The
    digest is over the CA coordinates near the site, rounded hard enough that a
    re-written PDB still matches and loosely enough that a different crystal
    does not. It is an identity check, not a similarity measure: anything but
    equality sends :func:`compare` to the superposition path.
    """
    point = np.asarray(center, dtype=float)
    rows: list[str] = []
    for residue in model[chain]:
        if residue.id[0] != " " or "CA" not in residue:
            continue
        coord = np.asarray(residue["CA"].coord, dtype=float)
        if float(np.linalg.norm(coord - point)) > radius:
            continue
        rows.append(
            f"{residue.id[1]}:{residue.get_resname().strip()}:"
            f"{coord[0]:.1f},{coord[1]:.1f},{coord[2]:.1f}"
        )
    if not rows:
        raise PharmacophoreError(
            f"No backbone within {radius:g} A of the site centre in chain {chain}, "
            "so the model has no frame to record."
        )
    digest = hashlib.sha256("|".join(rows).encode("utf-8")).hexdigest()
    return digest[:16]


def _partner_for(point: np.ndarray, pose: PoseFeatures,
                 radius: float = PARTNER_A) -> Optional[np.ndarray]:
    """The receptor atom a feature at ``point`` hydrogen bonds to, if any.

    Found through PLIP's contact points rather than by searching the receptor:
    PLIP already decided what counts as a hydrogen bond, and a second, looser
    geometric rule here would disagree with the fingerprint the same pose
    reports.
    """
    best: Optional[np.ndarray] = None
    best_distance = radius
    for key, ligand_point in pose.contact_points.items():
        if not key.endswith(":hbond"):
            continue
        distance = float(np.linalg.norm(point - np.asarray(ligand_point, dtype=float)))
        if distance < best_distance and key in pose.partner_points:
            best_distance = distance
            best = np.asarray(pose.partner_points[key], dtype=float)
    return best


def cluster_features(poses: list[PoseFeatures], match_a: float = MATCH_A,
                     ) -> list[FeatureCluster]:
    """Group the poses' features into consensus features, one vote per compound.

    The greedy one-member-per-structure scheme :func:`crystal_waters.cluster_waters`
    uses, with two differences. Matching is within a family, because a donor and
    a hydrophobe in the same place are two different requirements. And a cluster
    is keyed by compound rather than by pose, so a compound contributing several
    poses still votes once.
    """
    clusters: list[FeatureCluster] = []
    for pose in poses:
        for family in FAMILIES:
            mine = [f for f in pose.features if f.get("family") == family]
            if not mine:
                continue
            points = np.array([f["position"] for f in mine], dtype=float).reshape(-1, 3)
            here = [c for c in clusters if c.family == family]
            centres = np.array([c.position for c in here], dtype=float).reshape(-1, 3)

            taken: set[int] = set()
            for i, j, _d in match(centres, points, match_a):
                cluster, feature = here[i], mine[j]
                point = points[j]
                # One vote per compound: a second pose of the same compound
                # refines the position but does not add support.
                cluster.members.setdefault(pose.compound, []).append(point)
                cluster.refresh()
                _annotate(cluster, feature, point, pose)
                taken.add(j)

            for j, feature in enumerate(mine):
                if j in taken:
                    continue
                cluster = FeatureCluster(family=family, position=points[j])
                cluster.members[pose.compound] = [points[j]]
                _annotate(cluster, feature, points[j], pose)
                clusters.append(cluster)
    return clusters


def _annotate(cluster: FeatureCluster, feature: dict[str, Any],
              point: np.ndarray, pose: PoseFeatures) -> None:
    """Carry a feature's type, normal and receptor partner into its cluster."""
    if feature.get("type"):
        cluster.types.append(str(feature["type"]))
    normal = feature.get("normal")
    if normal:
        cluster.normals.append(np.asarray(normal, dtype=float))
    if cluster.family in ("donor", "acceptor"):
        partner = _partner_for(point, pose)
        if partner is not None:
            cluster.partners.append(partner)


def _mean_direction(vectors: list[np.ndarray]) -> Optional[list[float]]:
    """Mean of unit vectors whose sign is arbitrary, as a unit vector.

    A ring normal's sign is a convention, so averaging raw vectors cancels. The
    principal axis of their outer products does not.
    """
    if not vectors:
        return None
    stacked = np.array(vectors, dtype=float).reshape(-1, 3)
    norms = np.linalg.norm(stacked, axis=1, keepdims=True)
    good = norms[:, 0] > 1e-9
    if not good.any():
        return None
    unit = stacked[good] / norms[good]
    tensor = unit.T @ unit
    try:
        values, basis = np.linalg.eigh(tensor)
    except np.linalg.LinAlgError:
        return None
    axis = np.asarray(basis[:, int(np.argmax(values))], dtype=float)
    first = next((v for v in axis if abs(v) > 1e-9), 0.0)
    if first < 0:
        axis = -axis
    return [round(float(v), 4) for v in axis]


def _select(rows: list, max_features: int, max_per_family: Optional[int],
            ) -> tuple[list, list]:
    """Which of the surviving clusters make the model, taken family by family.

    Not simply the top ``max_features`` by support, and the difference is the
    whole usefulness of the model. RDKit's feature factory emits a
    ``Hydrophobe`` for every aromatic carbon and most aliphatic ones, so
    hydrophobics outnumber everything else several times over and are the most
    frequently shared by construction. Taking the top seven by support on the
    DEL library against PGK2 returned seven hydrophobics clustered on LEU257
    and PHE292 -- a model that says "be greasy here", cannot distinguish the
    paralogs, and cannot even be expressed in Pharao's vocabulary.

    So the families take turns, best-supported first within each, which is what
    gives a published model its two aromatics, a donor and an acceptor rather
    than five of one thing. ``max_per_family`` is the explicit cap for a caller
    who wants one; by default the round robin is the cap.
    """
    by_family: dict[str, list] = {}
    for row in rows:
        by_family.setdefault(row[0].family, []).append(row)

    # Families ordered by their best member, so the strongest evidence still
    # leads the model.
    order = sorted(by_family, key=lambda f: -by_family[f][0][1])
    kept: list = []
    position = 0
    while len(kept) < max_features:
        took = False
        for family in order:
            if len(kept) >= max_features:
                break
            group = by_family[family]
            if position >= len(group):
                continue
            if max_per_family is not None and position >= max_per_family:
                continue
            kept.append(group[position])
            took = True
        if not took:
            break
        position += 1

    chosen = {id(row) for row in kept}
    dropped = [row for row in rows if id(row) not in chosen]
    # Report in support order, so the table reads as a ranking.
    kept.sort(key=lambda row: (-row[1], row[2]))
    return kept, dropped


def tolerance_for(spread: float, fixed: Optional[float] = None) -> float:
    """The radius a feature matches within.

    ``fixed`` overrides, and is still clamped: a caller asking for 0.2 A is
    asking for a model that rejects docking's own noise.
    """
    value = spread if fixed is None else float(fixed)
    return round(float(min(max(value, MIN_TOLERANCE_A), MAX_TOLERANCE_A)), 2)


def excluded_volumes(model: Any, chain: str, features: list[dict[str, Any]],
                     waters: list[dict[str, Any]],
                     radius: float = EXCLUSION_RADIUS_A) -> list[dict[str, Any]]:
    """Where a ligand atom cannot go: receptor atoms near the features, and
    waters no pose displaced.

    Scoped to the neighbourhood of the features rather than the whole pocket,
    because an exclusion sphere 12 A from every feature constrains nothing a
    feature match had not already decided.
    """
    from Bio.PDB.Polypeptide import is_aa

    if not features:
        return []
    points = np.array([f["position"] for f in features], dtype=float).reshape(-1, 3)
    out: list[dict[str, Any]] = []

    for residue in model[chain]:
        if residue.id[0] != " " or not is_aa(residue, standard=True):
            continue
        for atom in residue:
            if atom.element == "H":
                continue
            coord = np.asarray(atom.coord, dtype=float)
            distance = float(np.linalg.norm(points - coord, axis=1).min())
            if distance <= radius:
                out.append({
                    "kind": "receptor",
                    "position": [round(float(v), 3) for v in coord],
                    "radius_a": 1.4,
                    "label": f"{residue.get_resname().strip()}{residue.id[1]}:{atom.get_id()}",
                })

    for water in waters:
        if water.get("displaced"):
            continue
        out.append({
            "kind": "water",
            "position": [round(float(v), 3) for v in water["position"]],
            "radius_a": 1.4,
            "label": water.get("label") or "HOH",
        })
    return out


def water_status(model: Any, keep_labels: list[str],
                 poses: list[PoseFeatures],
                 threshold: float = WATER_DISPLACED_A) -> list[dict[str, Any]]:
    """For each kept water, whether any pose put an atom on top of it.

    A water a ligand displaces is not an obstacle, it is an opportunity that
    some compound already took; a water nothing displaces is a wall. The model
    needs the difference, so it is measured rather than assumed.

    Uses each pose's full heavy-atom coordinates when available, falling back
    to feature centroids only for callers that did not supply ``heavy_atoms``.
    """
    from .pocket import WATER_RESNAMES

    wanted = {str(label).strip().upper() for label in keep_labels}
    rows: list[dict[str, Any]] = []
    all_points: list[np.ndarray] = []
    for pose in poses:
        if pose.heavy_atoms:
            all_points.extend(np.asarray(pt, dtype=float) for pt in pose.heavy_atoms)
        else:
            all_points.extend(
                np.asarray(f["position"], dtype=float) for f in pose.features
            )
    cloud = np.array(all_points, dtype=float).reshape(-1, 3) if all_points else None

    for ch in model:
        for residue in ch:
            if residue.get_resname().strip().upper() not in WATER_RESNAMES:
                continue
            if residue_label(residue).upper() not in wanted:
                continue
            oxygen = next((a for a in residue if a.element != "H"), None)
            if oxygen is None:
                continue
            coord = np.asarray(oxygen.coord, dtype=float)
            nearest = (
                float(np.linalg.norm(cloud - coord, axis=1).min())
                if cloud is not None and len(cloud)
                else float("inf")
            )
            nearest_val = round(nearest, 2) if nearest != float("inf") else None
            rows.append({
                "label": residue_label(residue),
                "position": [round(float(v), 3) for v in coord],
                "nearest_atom_a": nearest_val,
                "nearest_feature_a": nearest_val,
                "displaced": nearest <= threshold,
            })
    return rows


def build(poses: list[PoseFeatures], model: Any, chain: str,
          center: np.ndarray, *, receptor_ref: str = "",
          min_support: float = DEFAULT_MIN_SUPPORT,
          max_features: int = DEFAULT_MAX_FEATURES,
          tolerance_a: Optional[float] = None,
          max_per_family: Optional[int] = None,
          match_a: float = MATCH_A,
          with_exclusions: bool = True,
          keep_waters: Optional[list[str]] = None,
          min_required_features: int = DEFAULT_MIN_REQUIRED) -> dict[str, Any]:
    """A pharmacophore model from a set of docked poses.

    ``poses`` must all be in one receptor's frame -- that is what docking into
    one receptor produces, and the frame fingerprint records which receptor so
    a later comparison cannot forget.
    """
    if not poses:
        raise PharmacophoreError("No poses were given, so there is nothing to model.")
    if not 0.0 < min_support <= 1.0:
        raise PharmacophoreError(
            f"min_support must be in (0, 1], not {min_support}."
        )
    if max_features < 1:
        raise PharmacophoreError(f"max_features must be at least 1, not {max_features}.")

    compounds = sorted({p.compound for p in poses})
    total = len(compounds)
    clusters = cluster_features(poses, match_a=match_a)

    scored = []
    for cluster in clusters:
        fraction = cluster.support / total if total else 0.0
        spread = cluster.spread()
        scored.append((cluster, fraction, spread))
    # Ranked by support, then by tightness: two features carried by every
    # compound are separated by which of them every compound agrees on.
    scored.sort(key=lambda row: (-row[1], row[2]))

    above = [row for row in scored if row[1] + 1e-9 >= min_support]
    kept_rows, dropped_rows = _select(above, max_features, max_per_family)

    features: list[dict[str, Any]] = []
    for index, (cluster, fraction, spread) in enumerate(kept_rows):
        entry: dict[str, Any] = {
            "index": index,
            "family": cluster.family,
            "position": [round(float(v), 3) for v in cluster.position],
            "tolerance_a": tolerance_for(spread, tolerance_a),
            "spread_a": round(spread, 2),
            "anisotropy_a": cluster.anisotropy(),
            "support": cluster.support,
            "of": total,
            "fraction": round(fraction, 3),
            "compounds": sorted(cluster.members),
            "types": sorted(set(cluster.types)),
            "projected_point": None,
            "normal": None,
            "residues": [],
        }
        if cluster.family in ("donor", "acceptor") and cluster.partners:
            entry["projected_point"] = [
                round(float(v), 3) for v in np.mean(cluster.partners, axis=0)
            ]
        if cluster.family == "aromatic":
            entry["normal"] = _mean_direction(cluster.normals)
        features.append(entry)

    _annotate_residues(features, model, chain)

    waters = water_status(model, list(keep_waters or []), poses)
    exclusions = (
        excluded_volumes(model, chain, features, waters) if with_exclusions else []
    )

    return {
        "features": features,
        "excluded_volumes": exclusions,
        "waters": waters,
        "frame": {
            "receptor_ref": receptor_ref,
            "fingerprint": frame_fingerprint(model, chain, center),
            "chain": chain,
            "center": [round(float(v), 3) for v in np.asarray(center, dtype=float)],
        },
        "compounds": compounds,
        "poses": len(poses),
        "thresholds": {
            "min_support": min_support,
            "max_features": max_features,
            "max_per_family": max_per_family,
            "tolerance_a": tolerance_a,
            "match_a": match_a,
            "min_required_features": min_required_features,
        },
        "dropped": [
            {
                "family": cluster.family,
                "fraction": round(fraction, 3),
                "spread_a": round(spread, 2),
                "reason": (
                    f"beyond max_features {max_features}, or its family's turn"
                ),
            }
            for cluster, fraction, spread in dropped_rows
        ],
        "below_support": len(scored) - len(above),
        "min_required_features": min(min_required_features, len(features)),
    }


def _annotate_residues(features: list[dict[str, Any]], model: Any, chain: str,
                       radius: float = PARTNER_A + 1.0) -> None:
    """Name the residues each feature sits against.

    A chemist reads "the donor against TYR242" and a residue-numbered
    fingerprint joins on it, so the annotation is carried even though the
    feature itself is keyed on position and family.
    """
    from Bio.PDB.Polypeptide import is_aa

    if not features:
        return
    points = np.array([f["position"] for f in features], dtype=float).reshape(-1, 3)
    near: list[set[str]] = [set() for _ in features]
    for residue in model[chain]:
        if residue.id[0] != " " or not is_aa(residue, standard=True):
            continue
        coords = np.array(
            [a.coord for a in residue if a.element != "H"], dtype=float
        ).reshape(-1, 3)
        if not len(coords):
            continue
        distances = np.linalg.norm(
            points[:, None, :] - coords[None, :, :], axis=2
        ).min(axis=1)
        name = f"{residue.get_resname().strip()}{residue.id[1]}"
        for i, distance in enumerate(distances):
            if distance <= radius:
                near[i].add(name)
    for feature, names in zip(features, near):
        feature["residues"] = sorted(names)


def compare(target: dict[str, Any], counter: dict[str, Any], *,
            target_model: Any = None, counter_model: Any = None,
            target_chain: str = "", counter_chain: str = "",
            match_a: float = MATCH_A) -> dict[str, Any]:
    """What the on-target pharmacophore asks for that the off-target does not.

    Refuses rather than guesses when the two models are in different frames and
    no superposition can be fitted. Comparing two crystals' coordinates directly
    produced a Jaccard of 0.714 over points 25 A apart, which is the failure
    this function exists to make impossible.

    The output is a selectivity model rather than a set difference: the
    on-target's features are what a selective ligand must present, and the
    off-target's unmatched features become exclusion volumes, because the way
    to miss the off-target is to put nothing where it wants something.
    """
    same_frame = (
        target["frame"]["fingerprint"] == counter["frame"]["fingerprint"]
    )
    transform = None
    fit: dict[str, Any] = {"superposed": False, "same_frame": same_frame}

    if not same_frame:
        if target_model is None or counter_model is None:
            raise PharmacophoreError(
                "These two models are in different receptor frames "
                f"({target['frame']['fingerprint']} and "
                f"{counter['frame']['fingerprint']}), so their coordinates are "
                "not comparable. Pass both receptors so the pockets can be "
                "superposed first."
            )
        chain_t = target_chain or target["frame"].get("chain") or ""
        chain_c = counter_chain or counter["frame"].get("chain") or ""
        try:
            transform, identity = pocket_superposition(
                counter_model, target_model, chain_c, chain_t,
                np.asarray(target["frame"]["center"], dtype=float),
            )
        except PocketError as exc:
            raise PharmacophoreError(
                f"The two pockets could not be superposed, so their "
                f"pharmacophores cannot be compared: {exc}"
            ) from exc
        fit = {
            "superposed": True,
            "same_frame": False,
            "rms_a": round(float(transform.rms), 3),
            "atoms": int(transform.atoms),
            "scope": transform.scope,
            "identity": round(float(identity), 3),
        }

    def placed(feature: dict[str, Any]) -> np.ndarray:
        point = np.asarray(feature["position"], dtype=float)
        return transform.apply(point.reshape(1, 3))[0] if transform else point

    target_points = [np.asarray(f["position"], dtype=float) for f in target["features"]]
    counter_points = [placed(f) for f in counter["features"]]

    shared, target_only, counter_only = [], [], []
    paired_t: set[int] = set()
    paired_c: set[int] = set()

    for i, tf in enumerate(target["features"]):
        for j, cf in enumerate(counter["features"]):
            if j in paired_c or tf["family"] != cf["family"]:
                continue
            gap = float(np.linalg.norm(target_points[i] - counter_points[j]))
            if gap <= max(tf["tolerance_a"], cf["tolerance_a"], match_a):
                shared.append({
                    "family": tf["family"],
                    "target_index": i,
                    "counter_index": j,
                    "gap_a": round(gap, 2),
                    "target_residues": tf["residues"],
                    "counter_residues": cf["residues"],
                    "target_spread_a": tf["spread_a"],
                    "counter_spread_a": cf["spread_a"],
                    # A feature both pockets want but one holds much more
                    # tightly is a narrower sub-pocket, which is what a
                    # selective substitution looks like from here.
                    "spread_ratio": (
                        round(cf["spread_a"] / tf["spread_a"], 2)
                        if tf["spread_a"] > 0.05 else None
                    ),
                })
                paired_t.add(i)
                paired_c.add(j)
                break

    for i, tf in enumerate(target["features"]):
        if i not in paired_t:
            target_only.append({**tf, "role": "required"})
    for j, cf in enumerate(counter["features"]):
        if j not in paired_c:
            counter_only.append({
                **cf,
                "position": [round(float(v), 3) for v in counter_points[j]],
                "role": "avoid",
            })

    # Positive design, then negative design.
    selectivity = {
        "required": [
            {**f, "index": n} for n, f in enumerate(target_only)
        ],
        "shared": shared,
        "excluded_volumes": [
            {
                "kind": "counter_feature",
                "position": f["position"],
                "radius_a": f["tolerance_a"],
                "label": f"{f['family']} of the counter-target"
                         + (f" at {', '.join(f['residues'][:2])}" if f["residues"] else ""),
            }
            for f in counter_only
        ],
    }

    union = len(shared) + len(target_only) + len(counter_only)
    return {
        "fit": fit,
        "shared": shared,
        "target_only": target_only,
        "counter_only": counter_only,
        "selectivity": selectivity,
        "jaccard": round(len(shared) / union, 3) if union else 0.0,
        "mean_shared_gap_a": (
            round(float(np.mean([s["gap_a"] for s in shared])), 2) if shared else None
        ),
    }


#: LigandScout's family names, for the `.pml` export.
_PML_FAMILY = {
    "donor": "HBD",
    "acceptor": "HBA",
    "aromatic": "AR",
    "hydrophobic": "H",
    "cation": "PI",
    "anion": "NI",
    "metal": "M",
}


def to_pml(model: dict[str, Any], name: str = "aevom") -> str:
    """The model as LigandScout Pharmaceutical Markup Language.

    So a model can leave Aevom. PML is the format the commercial tools read,
    and a pharmacophore nobody else can open is a result that cannot be
    checked. Directional features are written as LigandScout writes them --
    an origin and a target point -- which is the whole reason the projected
    point was carried this far.
    """
    from xml.etree.ElementTree import Element, SubElement, tostring

    root = Element("pharmacophore", {"name": name, "pharmacophoreType": "LIGAND_SCOUT"})
    for feature in model.get("features", []):
        family = _PML_FAMILY.get(feature["family"], "H")
        position = feature["position"]
        tolerance = f"{feature['tolerance_a']:.2f}"
        if family in ("HBD", "HBA") and feature.get("projected_point"):
            node = SubElement(root, "vector", {
                "name": family,
                "featureId": f"f{feature['index']}",
                "optional": "false",
                "disabled": "false",
                "weight": f"{feature['fraction']:.2f}",
                "hasSyntheticProjectedPoint": "false",
                "pointsToLigand": "false" if family == "HBD" else "true",
            })
            origin, target = position, feature["projected_point"]
            if family == "HBA":
                origin, target = target, origin
            SubElement(node, "origin", _point(origin, tolerance))
            SubElement(node, "target", _point(target, tolerance))
        elif family == "AR" and feature.get("normal"):
            node = SubElement(root, "plane", {
                "name": family,
                "featureId": f"f{feature['index']}",
                "optional": "false",
                "disabled": "false",
                "weight": f"{feature['fraction']:.2f}",
            })
            SubElement(node, "position", _point(position, tolerance))
            SubElement(node, "normal", _point(feature["normal"], tolerance))
        else:
            node = SubElement(root, "point", {
                "name": family,
                "featureId": f"f{feature['index']}",
                "optional": "false",
                "disabled": "false",
                "weight": f"{feature['fraction']:.2f}",
            })
            SubElement(node, "position", _point(position, tolerance))

    for n, volume in enumerate(model.get("excluded_volumes", [])):
        node = SubElement(root, "volume", {
            "type": "exclusion",
            "featureId": f"ev{n}",
            "optional": "false",
            "disabled": "false",
            "weight": "1.0",
        })
        SubElement(node, "position", _point(volume["position"], f"{volume['radius_a']:.2f}"))

    return tostring(root, encoding="unicode")


def _point(xyz: Any, tolerance: str) -> dict[str, str]:
    return {
        "x3": f"{float(xyz[0]):.4f}",
        "y3": f"{float(xyz[1]):.4f}",
        "z3": f"{float(xyz[2]):.4f}",
        "tolerance": tolerance,
    }


def _feature_direction_ok(
    model_feature: dict[str, Any],
    pose_feature: dict[str, Any],
    *,
    max_hbond_cos: float,
    min_aromatic_cos: float,
) -> bool:
    """Validate donor/acceptor vector alignment and aromatic ring-plane orientation.

    Checks are applied whenever BOTH the model feature and the pose feature
    carry directional geometry, preserving backwards compatibility for fixtures
    or callers that provide positions only.
    """
    family = model_feature["family"]
    if family in ("donor", "acceptor"):
        proj = model_feature.get("projected_point")
        dvecs = pose_feature.get("direction_vectors")
        if proj is not None and dvecs:
            target = np.asarray(proj, dtype=float) - np.asarray(
                pose_feature["position"], dtype=float
            )
            norm = float(np.linalg.norm(target))
            if norm < 1e-6:
                target = np.asarray(proj, dtype=float) - np.asarray(
                    model_feature["position"], dtype=float
                )
                norm = float(np.linalg.norm(target))
            if norm >= 1e-6:
                t_unit = target / norm
                best_cos = -1.0
                for dv in dvecs:
                    v = np.asarray(dv, dtype=float)
                    vn = float(np.linalg.norm(v))
                    if vn > 1e-6:
                        best_cos = max(best_cos, float(np.dot(v / vn, t_unit)))
                if best_cos < max_hbond_cos:
                    return False
    elif family == "aromatic":
        m_norm = model_feature.get("normal")
        p_norm = pose_feature.get("normal")
        if m_norm is not None and p_norm is not None:
            mn = np.asarray(m_norm, dtype=float)
            pn = np.asarray(p_norm, dtype=float)
            ml = float(np.linalg.norm(mn))
            pl = float(np.linalg.norm(pn))
            if ml > 1e-6 and pl > 1e-6:
                if abs(float(np.dot(mn / ml, pn / pl))) < min_aromatic_cos:
                    return False
    return True


def score_pose(
    model: dict[str, Any],
    features: list[dict[str, Any]],
    *,
    heavy_atoms: Optional[list[list[float]]] = None,
    max_hbond_angle_deg: float = 60.0,
    min_aromatic_cos: float = 0.5,
) -> dict[str, Any]:
    """How well one posed ligand matches a model, matching on absolute position.

    The cheap and exact half of screening. A docked pose is already in the
    receptor's frame, so there is nothing to align: a feature either falls
    inside a model feature's tolerance (with compatible H-bond / ring-plane
    orientation when directional data is present) or it does not.

    Excluded-volume clashes are evaluated against **all ligand heavy atoms**
    when ``heavy_atoms`` is supplied, falling back to feature centroids only
    when ``heavy_atoms is None`` for backwards compatibility.
    """
    import math

    max_hbond_cos = math.cos(math.radians(float(max_hbond_angle_deg)))
    matched, missed = [], []
    direction_mismatches: list[dict[str, Any]] = []
    used: set[int] = set()
    points = {
        family: np.array(
            [f["position"] for f in features if f.get("family") == family],
            dtype=float,
        ).reshape(-1, 3)
        for family in FAMILIES
    }
    indices = {
        family: [i for i, f in enumerate(features) if f.get("family") == family]
        for family in FAMILIES
    }

    for feature in model.get("features", []):
        family = feature["family"]
        candidates = points.get(family)
        centre = np.asarray(feature["position"], dtype=float)
        best, best_distance = None, feature["tolerance_a"]
        saw_dir_mismatch = False
        if candidates is not None and len(candidates):
            distances = np.linalg.norm(candidates - centre, axis=1)
            for order in np.argsort(distances):
                dist = float(distances[order])
                if dist > best_distance:
                    break
                index = indices[family][int(order)]
                if index in used:
                    continue
                if not _feature_direction_ok(
                    feature,
                    features[index],
                    max_hbond_cos=max_hbond_cos,
                    min_aromatic_cos=min_aromatic_cos,
                ):
                    saw_dir_mismatch = True
                    continue
                best, best_distance = index, dist
                break
        if best is None:
            miss_entry: dict[str, Any] = {
                "index": feature["index"],
                "family": family,
                "residues": feature["residues"],
            }
            if saw_dir_mismatch:
                miss_entry["reason"] = "direction_mismatch"
                direction_mismatches.append(miss_entry)
            missed.append(miss_entry)
        else:
            used.add(best)
            matched.append({"index": feature["index"], "family": family,
                            "distance_a": round(best_distance, 2),
                            "ligand_position": [
                                round(float(v), 3) for v in features[best]["position"]
                            ],
                            "residues": feature["residues"]})

    # Indices into the model's own excluded_volumes, so a viewer can colour
    # the volumes this pose sits on. Prefer full heavy-atom coordinates so a
    # non-feature substituent (e.g. bulky methyl/halogen) sitting on an
    # excluded volume is caught rather than ignored.
    clashed_volumes: list[int] = []
    if model.get("excluded_volumes"):
        if heavy_atoms is not None:
            ligand = (
                np.asarray(heavy_atoms, dtype=float).reshape(-1, 3)
                if len(heavy_atoms)
                else np.zeros((0, 3), dtype=float)
            )
        elif features:
            ligand = np.array(
                [f["position"] for f in features], dtype=float
            ).reshape(-1, 3)
        else:
            ligand = np.zeros((0, 3), dtype=float)
        if len(ligand):
            for n, volume in enumerate(model["excluded_volumes"]):
                centre = np.asarray(volume["position"], dtype=float)
                if float(np.linalg.norm(ligand - centre, axis=1).min()) < volume["radius_a"]:
                    clashed_volumes.append(n)
    clashes = len(clashed_volumes)

    required = model.get("min_required_features", DEFAULT_MIN_REQUIRED)
    total = len(model.get("features", []))
    return {
        "matched": matched,
        "missed": missed,
        "direction_mismatches": direction_mismatches,
        "num_matched": len(matched),
        "num_features": total,
        "clashes": clashes,
        "clashed_volumes": clashed_volumes,
        "fit": round(len(matched) / total, 3) if total else 0.0,
        # The weighted form, so a feature every compound showed counts for more
        # than one that half of them did.
        "weighted_fit": round(
            sum(
                next(f["fraction"] for f in model["features"] if f["index"] == m["index"])
                for m in matched
            ) / sum(f["fraction"] for f in model["features"]), 3
        ) if total else 0.0,
        "passes": len(matched) >= required and clashes == 0,
        "min_required_features": required,
    }
