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

"""Trajectory analyses run inside the service, where the trajectory already is.

Two of them. Ligand-in-pocket RMSD fits on the pocket backbone and measures the
ligand's heavy atoms. Hydration-site analysis clusters water oxygens into the
places water is reliably found, and counts the hydrogen bonds each one makes.

The hydration half is the Young clustering that Rudling, Orro and Carlsson used
(J. Chem. Inf. Model. 2018, 58, 350): take the water with the most neighbours
within a radius, call that a site, remove its members, repeat. Its occupancy --
the fraction of frames that contributed -- is what makes a site "conserved",
and it is calibrated: against crystal waters the predictive rate rises roughly
linearly with occupancy, and sites above 0.86 matched a crystallographic water
75% of the time.

Thresholds are deliberately *not* applied here. This emits every site down to
an occupancy floor, with its per-partner hydrogen-bond fractions, so that
choosing a cutoff later is a re-read of a small JSON rather than another
simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

POCKET_CUTOFF_NM = 0.6

# Hydration-site analysis. Lengths in nm, because that is what the trajectory
# is in; the emitted JSON converts to angstrom, which is what the thresholds
# downstream are quoted in.
CLUSTER_RADIUS_NM = 0.1          # Young's 1 A sphere
SITE_OCCUPANCY_FLOOR = 0.3       # Rudling stops here; below it a site is not reported at all
HBOND_DISTANCE_NM = 0.35         # donor-acceptor heavy-atom distance
HBOND_ANGLE_DEG = 120.0          # angle at the hydrogen, D-H...A
_POLAR = frozenset({"N", "O"})


@dataclass
class PocketFit:
    """Atoms to fit (pocket CA) and measure (ligand heavy atoms), and the reference frame."""

    fit: np.ndarray
    ligand: np.ndarray
    reference: np.ndarray  # (n_atoms, 3) nm

    def rmsd(self, positions: np.ndarray) -> float:
        return ligand_rmsd(self.reference, positions, self.fit, self.ligand)


def pocket_fit(topology, positions_nm: np.ndarray, ligand_atoms: list[int]) -> PocketFit:
    """Pocket CA atoms within POCKET_CUTOFF_NM of a ligand heavy atom (all CA if none are that close)."""
    atoms = list(topology.atoms())
    ligand = np.array([i for i in ligand_atoms if atoms[i].element is not None and atoms[i].element.symbol != "H"])
    ca = np.array([a.index for a in atoms if a.name == "CA" and a.index not in set(ligand_atoms)])
    if len(ligand) == 0 or len(ca) == 0:
        raise ValueError("a ligand RMSD needs ligand heavy atoms and protein CA atoms")
    distances = np.linalg.norm(positions_nm[ca][:, None, :] - positions_nm[ligand][None, :, :], axis=-1)
    pocket = ca[distances.min(axis=1) <= POCKET_CUTOFF_NM]
    if len(pocket) < 3:
        pocket = ca
    return PocketFit(fit=pocket, ligand=ligand, reference=np.array(positions_nm, dtype=float))


def _kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation and centroids that best superpose ``mobile`` onto ``target``."""
    mobile_center, target_center = mobile.mean(axis=0), target.mean(axis=0)
    covariance = (mobile - mobile_center).T @ (target - target_center)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1.0, 1.0, sign]) @ vt
    return rotation, mobile_center, target_center


def ligand_rmsd(reference: np.ndarray, positions: np.ndarray, fit: np.ndarray, ligand: np.ndarray) -> float:
    """Ligand heavy-atom RMSD (nm) after superposing ``positions`` on ``reference`` by the ``fit`` atoms."""
    rotation, mobile_center, target_center = _kabsch(positions[fit], reference[fit])
    moved = (positions[ligand] - mobile_center) @ rotation + target_center
    return float(np.sqrt(((moved - reference[ligand]) ** 2).sum(axis=1).mean()))


@dataclass
class HydrationSpec:
    """Which atoms a hydration analysis watches, indexed into the *recorded* selection.

    Built once from the starting frame. The protein is restrained during a run
    of this kind, so the set of polar partners near the site does not change;
    their coordinates are still read every frame rather than assumed, because
    a restraint holds atoms near a reference, it does not freeze them.
    """

    center: np.ndarray            # (3,) nm
    radius_nm: float
    water_o: np.ndarray           # (W,) oxygen index per site-candidate water
    water_h: np.ndarray           # (W, 2) its hydrogens
    polar_heavy: np.ndarray       # (P,) protein N/O within reach of the site
    polar_h: np.ndarray           # (P, 2) attached hydrogens, -1 where there are none
    polar_labels: list[str]       # "A:ASP123:OD1", one per polar_heavy
    anchor: int                   # protein atom the site is imaged against
    anchor_reference: np.ndarray  # (3,) nm, the anchor's starting position
    site_heavy: np.ndarray        # (S,) protein heavy atoms lining the site
    site_reference: np.ndarray    # (S, 3) nm, where the restraint is holding them
    # Starting frame minus the caller's frame (see carry_center); reported
    # positions have it subtracted.
    frame_shift: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def tracked(self) -> np.ndarray:
        """Every index this analysis reads, so a frame can be sliced once."""
        parts = [self.water_o, self.water_h.reshape(-1), self.polar_heavy,
                 self.polar_h[self.polar_h >= 0].reshape(-1), self.site_heavy,
                 np.array([self.anchor])]
        return np.unique(np.concatenate(parts).astype(int))


def carry_center(center_nm: np.ndarray, reference_nm: np.ndarray, start_nm: np.ndarray,
                 candidates: np.ndarray, radius_nm: float) -> tuple[np.ndarray, np.ndarray]:
    """Move a site centre from the system file's frame into the run's starting frame.

    The caller places the centre against ``system.pdb``, which the equilibration
    writes with every molecule wrapped into the box; the run starts from the
    checkpoint, which is not wrapped. When wrapping moved the protein by a box
    vector the two disagree by that vector, and a centre used as given lands a
    box-length from the pocket: no protein near it, no waters, an empty map and
    no error. It happened to one BRD4 bromodomain and not the other.

    The shift is read off the protein atoms around the centre in the reference
    frame -- the median, since every one of them moved by the same lattice
    vector give or take the PDB's rounding. Returns the centre in the starting
    frame and the shift, which the report subtracts again so that the sites come
    back in the frame the caller holds.
    """
    center = np.asarray(center_nm, dtype=float)
    candidates = np.asarray(candidates, dtype=int)
    reference = np.asarray(reference_nm, dtype=float)[candidates]
    near = np.linalg.norm(reference - center, axis=1) <= radius_nm
    if not near.any():
        return center, np.zeros(3)
    shift = np.median(np.asarray(start_nm, dtype=float)[candidates][near] - reference[near], axis=0)
    return center + shift, shift


def build_hydration_spec(topology, positions_nm: np.ndarray, center_nm: np.ndarray,
                         radius_nm: float,
                         residue_map: Optional[dict[int, tuple[str, str, str]]] = None) -> HydrationSpec:
    """Pick the waters and polar partners around ``center_nm`` from a starting frame.

    ``topology`` and ``positions_nm`` are the *recorded* selection, so the
    indices returned address trajectory frames directly. Waters are taken by a
    generous radius -- every water that could reach the site, not only those in
    it at frame zero -- because which water sits where is the question.
    """
    from .prep import SOLVENT_IONS, WATER_RESIDUES

    atoms = list(topology.atoms())
    if len(atoms) != len(positions_nm):
        raise ValueError("hydration spec needs positions for exactly the recorded atoms")
    center = np.asarray(center_nm, dtype=float)

    water_o, water_h = [], []
    for residue in topology.residues():
        if residue.name not in WATER_RESIDUES:
            continue
        oxygen = [a.index for a in residue.atoms() if a.element is not None and a.element.symbol == "O"]
        hydrogens = [a.index for a in residue.atoms() if a.element is not None and a.element.symbol == "H"]
        if len(oxygen) != 1 or len(hydrogens) != 2:
            continue
        water_o.append(oxygen[0])
        water_h.append(hydrogens[:2])
    if not water_o:
        raise ValueError(
            "No water in the recorded atoms. A hydration analysis needs "
            "production.trajectory_atoms 'all'."
        )

    # Bonded hydrogens, so a protein donor can be told from a bare acceptor.
    attached: dict[int, list[int]] = {}
    for first, second in topology.bonds():
        for heavy, light in ((first, second), (second, first)):
            if (heavy.element is not None and heavy.element.symbol in _POLAR
                    and light.element is not None and light.element.symbol == "H"):
                attached.setdefault(heavy.index, []).append(light.index)

    # Polar partners within hydrogen-bonding reach of anything the site can hold.
    reach = radius_nm + HBOND_DISTANCE_NM
    polar, labels, polar_h = [], [], []
    for atom in atoms:
        if atom.element is None or atom.element.symbol not in _POLAR:
            continue
        if atom.residue.name in WATER_RESIDUES or atom.residue.name in SOLVENT_IONS:
            continue
        if float(np.linalg.norm(positions_nm[atom.index] - center)) > reach:
            continue
        polar.append(atom.index)
        hydrogens = attached.get(atom.index, [])[:2]
        polar_h.append(hydrogens + [-1] * (2 - len(hydrogens)))
        orig = (residue_map or {}).get(atom.residue.index)
        if orig is not None:
            chain, res_id, ins = orig
        else:
            chain = atom.residue.chain.id or "A"
            res_id = str(atom.residue.id).strip()
            ins = (getattr(atom.residue, "insertionCode", "") or "").strip()
        labels.append(f"{chain}:{atom.residue.name}{res_id}{ins}:{atom.name}")

    solvent = WATER_RESIDUES | set(SOLVENT_IONS)
    protein = [a.index for a in atoms if a.name == "CA" and a.residue.name not in solvent]
    if not protein:
        protein = [a.index for a in atoms if a.residue.name not in solvent]
    anchor = int(min(protein, key=lambda i: float(np.linalg.norm(positions_nm[i] - center))))

    # Ions are solvent. They are heavy, they are unrestrained, and they wander
    # through the site; counting them as part of it reported a 5.8 A "deformation"
    # for a CDK9 pocket whose protein had not moved.
    site_heavy = np.array([
        a.index for a in atoms
        if a.element is not None and a.element.symbol != "H"
        and a.residue.name not in WATER_RESIDUES and a.residue.name not in SOLVENT_IONS
        and float(np.linalg.norm(positions_nm[a.index] - center)) <= radius_nm
    ], dtype=int)

    return HydrationSpec(
        center=center,
        radius_nm=float(radius_nm),
        water_o=np.array(water_o, dtype=int),
        water_h=np.array(water_h, dtype=int).reshape(-1, 2),
        polar_heavy=np.array(polar, dtype=int),
        polar_h=np.array(polar_h, dtype=int).reshape(-1, 2) if polar else np.zeros((0, 2), dtype=int),
        polar_labels=labels,
        anchor=anchor,
        anchor_reference=np.asarray(positions_nm[anchor], dtype=float),
        site_heavy=site_heavy,
        site_reference=np.asarray(positions_nm, dtype=float)[site_heavy],
    )


@dataclass
class HydrationAccumulator:
    """Site-water positions frame by frame, kept until the run ends and can be clustered.

    One entry per water that was inside the site in a frame, so the arrays grow
    with occupancy rather than with the box. For a 4 ns run recorded every 2 ps
    with a couple of hundred waters in reach that is a few tens of MB.
    """

    spec: HydrationSpec
    frames: int = 0
    _xyz: list[np.ndarray] = field(default_factory=list)      # (k, 3) oxygen, per frame
    _h: list[np.ndarray] = field(default_factory=list)        # (k, 2, 3)
    _frame: list[np.ndarray] = field(default_factory=list)    # (k,)
    _polar: list[np.ndarray] = field(default_factory=list)    # (P, 3) per frame
    _polar_h: list[np.ndarray] = field(default_factory=list)  # (P, 2, 3)
    _deformation: list[float] = field(default_factory=list)   # site heavy-atom RMSD, nm
    _drift: list[float] = field(default_factory=list)         # site centroid displacement, nm

    def add_frame(self, xyz: np.ndarray, box: np.ndarray | None) -> None:
        """One frame of the recorded selection, in nm."""
        spec = self.spec
        frame = np.asarray(xyz, dtype=float)
        if box is not None and np.any(box):
            box = np.asarray(box, dtype=float)
            # Chunks are wrapped molecule by molecule, so the whole protein can
            # land in another image than the one the site centre was given in.
            # Bring the anchor to the image nearest where it started, then the
            # rest of the site to the image nearest the anchor.
            anchor = nearest_images(frame[[spec.anchor]], spec.anchor_reference, box)[0]
            tracked = spec.tracked
            frame = frame.copy()
            frame[tracked] = nearest_images(frame[tracked], anchor, box)

        oxygen = frame[spec.water_o]
        inside = np.linalg.norm(oxygen - spec.center, axis=1) <= spec.radius_nm
        if inside.any():
            self._xyz.append(oxygen[inside].astype(np.float32))
            self._h.append(frame[spec.water_h[inside]].astype(np.float32))
            self._frame.append(np.full(int(inside.sum()), self.frames, dtype=np.int32))
        else:
            self._xyz.append(np.zeros((0, 3), dtype=np.float32))
            self._h.append(np.zeros((0, 2, 3), dtype=np.float32))
            self._frame.append(np.zeros(0, dtype=np.int32))

        self._polar.append(frame[spec.polar_heavy].astype(np.float32))
        hydrogens = np.where(spec.polar_h[..., None] >= 0, frame[np.clip(spec.polar_h, 0, None)], np.nan)
        self._polar_h.append(hydrogens.astype(np.float32))
        if len(spec.site_heavy) >= 3:
            site = frame[spec.site_heavy]
            self._drift.append(float(np.linalg.norm(site.mean(axis=0) - spec.site_reference.mean(axis=0))))
            rotation, mobile_center, target_center = _kabsch(site, spec.site_reference)
            moved = (site - mobile_center) @ rotation + target_center
            self._deformation.append(float(np.sqrt(((moved - spec.site_reference) ** 2).sum(axis=1).mean())))
        self.frames += 1

    def site_motion(self) -> dict[str, Optional[float]]:
        """How still the pocket held: its shape, and its position in the box.

        Both matter, and they are different failures. Deformation is the Lill
        criterion -- hydration sites stop reproducing between structures whose
        binding sites differ by more than 0.5 A -- and is measured after
        superposition, so it sees only internal change. Drift is not superposed:
        the sites are clustered in the box's frame, so a pocket that holds its
        shape but slides still smears every site it carries.
        """
        if not self._deformation:
            return {"deformation_nm_mean": None, "deformation_nm_max": None,
                    "drift_nm_mean": None, "drift_nm_max": None}
        return {
            "deformation_nm_mean": float(np.mean(self._deformation)),
            "deformation_nm_max": float(np.max(self._deformation)),
            "drift_nm_mean": float(np.mean(self._drift)),
            "drift_nm_max": float(np.max(self._drift)),
        }

    def sites(self, cluster_radius_nm: float = CLUSTER_RADIUS_NM,
              occupancy_floor: float = SITE_OCCUPANCY_FLOOR) -> list[dict]:
        """Cluster the accumulated oxygens into hydration sites, best-occupied first."""
        if self.frames == 0 or not self._xyz:
            return []
        positions = np.concatenate(self._xyz).astype(float)
        if len(positions) == 0:
            return []
        hydrogens = np.concatenate(self._h).astype(float)
        frames = np.concatenate(self._frame)
        polar = np.stack(self._polar).astype(float)
        polar_h = np.stack(self._polar_h).astype(float)

        results = []
        for member in _young_clusters(positions, cluster_radius_nm, self.frames, occupancy_floor):
            occupied = np.unique(frames[member])
            occupancy = len(occupied) / self.frames
            results.append({
                "center_nm": positions[member].mean(axis=0),
                "occupancy": occupancy,
                "frames_occupied": len(occupied),
                "spread_nm": float(np.linalg.norm(
                    positions[member] - positions[member].mean(axis=0), axis=1).mean()),
                "hbonds": _hbond_fractions(
                    positions[member], hydrogens[member], frames[member],
                    polar, polar_h, self.spec.polar_labels, self.frames),
            })
        return results


def _young_clusters(positions: np.ndarray, radius: float, frames: int,
                    occupancy_floor: float) -> list[np.ndarray]:
    """Young's iterative clustering: densest sphere first, remove its members, repeat.

    Stops when the densest remaining sphere could not clear the floor even if
    every member came from a different frame, which is the cheap bound that
    makes this terminate long before the positions run out.
    """
    from scipy.spatial import cKDTree

    # One tree, and live-neighbour counts kept up to date rather than rebuilt:
    # removing a cluster only changes the count of points within 2 r of its
    # centre. Same clusters as rebuilding the tree over the survivors every
    # round -- which was 412 s against 4 s on 200k positions, a 4 ns run over
    # an 11 A site, and most of the job's wall time.
    minimum = max(1, int(np.ceil(occupancy_floor * frames)))
    clusters: list[np.ndarray] = []
    if len(positions) < minimum:
        return clusters
    tree = cKDTree(positions)
    alive = np.ones(len(positions), dtype=bool)
    counts = np.asarray(tree.query_ball_point(positions, r=radius, return_length=True), dtype=int)
    while True:
        masked = np.where(alive, counts, -1)
        best = int(np.argmax(masked))
        if masked[best] < minimum:
            break
        neighbours = np.asarray(tree.query_ball_point(positions[best], r=radius), dtype=int)
        member = np.sort(neighbours[alive[neighbours]])
        clusters.append(member)
        alive[member] = False
        affected = np.asarray(tree.query_ball_point(positions[best], r=2.0 * radius), dtype=int)
        affected = affected[alive[affected]]
        if len(affected):
            lists = tree.query_ball_point(positions[affected], r=radius)
            counts[affected] = [int(alive[np.asarray(n, dtype=int)].sum()) for n in lists]
    return clusters


def _hbond_fractions(oxygen: np.ndarray, hydrogen: np.ndarray, frames: np.ndarray,
                     polar: np.ndarray, polar_h: np.ndarray, labels: list[str],
                     total_frames: int) -> list[dict]:
    """Per-partner fraction of all frames in which this site hydrogen-bonds to it.

    Both directions count: the site's water donating to a protein acceptor, and
    a protein donor donating to the site's water. The denominator is every
    frame of the run, not only the occupied ones, so a partner's fraction can
    never exceed the site's own occupancy and the two are read on one scale.
    """
    if not labels or len(oxygen) == 0:
        return []
    cosine = np.cos(np.deg2rad(HBOND_ANGLE_DEG))

    separation = np.linalg.norm(polar[frames] - oxygen[:, None, :], axis=-1)
    close = separation <= HBOND_DISTANCE_NM
    if not close.any():
        return []

    # Water donates: angle at the water hydrogen, O-H...partner.
    donates = np.zeros_like(close)
    for h in range(hydrogen.shape[1]):
        arm = hydrogen[:, h, :] - oxygen
        to_partner = polar[frames] - hydrogen[:, h, None, :]
        donates |= _angle_ok(arm[:, None, :], to_partner, cosine)

    # Partner donates: angle at its hydrogen, N/O-H...water oxygen.
    accepts = np.zeros_like(close)
    for h in range(polar_h.shape[-2]):
        positions_h = polar_h[frames][:, :, h, :]
        arm = positions_h - polar[frames]
        to_water = oxygen[:, None, :] - positions_h
        accepts |= _angle_ok(arm, to_water, cosine) & ~np.isnan(positions_h).any(axis=-1)

    bonded = close & (donates | accepts)
    out = []
    for index in np.flatnonzero(bonded.any(axis=0)):
        occupied = np.unique(frames[bonded[:, index]])
        out.append({"partner": labels[index], "fraction": len(occupied) / total_frames})
    out.sort(key=lambda item: item["fraction"], reverse=True)
    return out


def _angle_ok(arm: np.ndarray, onward: np.ndarray, cosine: float) -> np.ndarray:
    """Is the angle at the hydrogen wide enough, given the two vectors leaving it?"""
    with np.errstate(invalid="ignore", divide="ignore"):
        a = arm / np.linalg.norm(arm, axis=-1, keepdims=True)
        b = onward / np.linalg.norm(onward, axis=-1, keepdims=True)
        # arm points D->H and onward H->A, so the angle between them is
        # 180 degrees minus D-H...A: a linear bond has them parallel. The test
        # D-H...A >= theta is therefore a . b >= cos(180 - theta) = -cos(theta).
        # Comparing against cos(theta) instead admits everything above
        # 180 - theta -- a 60 degree floor for a 120 degree criterion.
        return np.nan_to_num((a * b).sum(axis=-1), nan=-2.0) >= -cosine


def nearest_images(points: np.ndarray, anchor: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Each point moved to its periodic image nearest ``anchor`` (box in OpenMM's reduced form)."""
    delta = points - anchor
    for axis in (2, 1, 0):
        delta -= np.outer(np.round(delta[:, axis] / box[axis, axis]), box[axis])
    return anchor + delta


_nearest_images = nearest_images
