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

"""Hydration-site clustering, and the production restraint it depends on.

The clustering tests build a trajectory whose answer is known by construction:
waters are placed at chosen points for a chosen number of frames, so the site
positions and occupancies that come back can be checked rather than eyeballed.
That matters more here than in most analyses, because a hydration map has no
natural sanity check downstream -- a wrong one still writes a receptor and
still returns a docking score.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.analysis import (
    HBOND_DISTANCE_NM,
    HydrationAccumulator,
    HydrationSpec,
    build_hydration_spec,
    nearest_images,
)

FRAMES = 200


def _spec(waters: int = 3, center=(0.0, 0.0, 0.0), radius_nm: float = 1.0,
          polar=None, polar_labels=None) -> HydrationSpec:
    """A spec addressing a toy frame: ``waters`` O atoms, then their H pairs, then polars."""
    polar = np.zeros((0, 3)) if polar is None else np.asarray(polar, dtype=float)
    first_polar = waters * 3
    return HydrationSpec(
        center=np.asarray(center, dtype=float),
        radius_nm=radius_nm,
        water_o=np.arange(waters),
        water_h=np.arange(waters, waters * 3).reshape(waters, 2),
        polar_heavy=np.arange(first_polar, first_polar + len(polar)),
        polar_h=np.full((len(polar), 2), -1, dtype=int),
        polar_labels=list(polar_labels or [f"A:ASP{i}:OD1" for i in range(len(polar))]),
        anchor=0,
        anchor_reference=np.asarray(center, dtype=float),
        site_heavy=np.zeros(0, dtype=int),
        site_reference=np.zeros((0, 3)),
    )


def _frame(spec: HydrationSpec, placements: dict[int, np.ndarray], polar=None,
           hydrogen_direction=(1.0, 1.0, 1.0)) -> np.ndarray:
    """One frame: every water parked far away unless ``placements`` puts it somewhere.

    Both hydrogens sit 0.0957 nm out along ``hydrogen_direction``, so a test can
    point a water's O-H straight at a partner or away from it.
    """
    waters = len(spec.water_o)
    size = waters * 3 + len(spec.polar_heavy)
    direction = np.asarray(hydrogen_direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    xyz = np.full((size, 3), 99.0)
    for index, position in placements.items():
        xyz[index] = position
        xyz[spec.water_h[index]] = position + 0.0957 * direction
    if polar is not None:
        xyz[spec.polar_heavy] = np.asarray(polar, dtype=float)
    return xyz


def test_clustering_recovers_known_sites_and_their_occupancies():
    rng = np.random.default_rng(0)
    truth = {0: (np.array([0.0, 0.0, 0.0]), 1.0),
             1: (np.array([0.5, 0.0, 0.0]), 0.5),
             2: (np.array([0.0, 0.5, 0.0]), 0.1)}  # below the floor; must not be reported
    spec = _spec()
    accumulator = HydrationAccumulator(spec=spec)
    for frame in range(FRAMES):
        placements = {w: c + rng.normal(0, 0.02, 3)
                      for w, (c, occupancy) in truth.items() if frame < occupancy * FRAMES}
        accumulator.add_frame(_frame(spec, placements), None)

    sites = accumulator.sites(cluster_radius_nm=0.1, occupancy_floor=0.3)

    assert accumulator.frames == FRAMES
    assert len(sites) == 2, "the 10%-occupied site is under the floor and should be dropped"
    # Best-occupied first, and both land on the position they were built at.
    assert sites[0]["occupancy"] == pytest.approx(1.0)
    assert sites[0]["center_nm"] == pytest.approx(truth[0][0], abs=0.01)
    assert sites[1]["occupancy"] == pytest.approx(0.5, abs=0.01)
    assert sites[1]["center_nm"] == pytest.approx(truth[1][0], abs=0.01)


def test_one_water_hopping_between_two_places_is_two_sites_not_one():
    """Occupancy is per place, not per molecule: the distinction the method rests on."""
    spec = _spec(waters=1)
    accumulator = HydrationAccumulator(spec=spec)
    here, there = np.array([0.0, 0.0, 0.0]), np.array([0.4, 0.0, 0.0])
    for frame in range(FRAMES):
        accumulator.add_frame(_frame(spec, {0: here if frame % 4 else there}), None)

    sites = accumulator.sites(cluster_radius_nm=0.1, occupancy_floor=0.2)

    assert len(sites) == 2
    assert sites[0]["occupancy"] == pytest.approx(0.75)
    assert sites[1]["occupancy"] == pytest.approx(0.25)


def test_water_outside_the_radius_is_not_a_site():
    spec = _spec(waters=1, radius_nm=0.5)
    accumulator = HydrationAccumulator(spec=spec)
    for _ in range(FRAMES):
        accumulator.add_frame(_frame(spec, {0: np.array([2.0, 0.0, 0.0])}), None)

    assert accumulator.sites(occupancy_floor=0.1) == []


def test_hydrogen_bond_fractions_are_counted_against_the_whole_run():
    """A partner in reach for half the frames reads 0.5, not 1.0 of the occupied ones."""
    partner = np.array([[0.0, 0.30, 0.0]])          # within HBOND_DISTANCE_NM of the origin
    far = np.array([[0.0, 2.00, 0.0]])
    spec = _spec(waters=1, polar=partner, polar_labels=["A:ASP73:OD1"])
    accumulator = HydrationAccumulator(spec=spec)
    for frame in range(FRAMES):
        # The water sits in the same place throughout; the partner moves away.
        accumulator.add_frame(
            _frame(spec, {0: np.zeros(3)}, polar=partner if frame % 2 else far,
                   hydrogen_direction=(0.0, 1.0, 0.0)), None)

    sites = accumulator.sites(occupancy_floor=0.5)

    assert len(sites) == 1 and sites[0]["occupancy"] == pytest.approx(1.0)
    bonds = {b["partner"]: b["fraction"] for b in sites[0]["hbonds"]}
    assert bonds["A:ASP73:OD1"] == pytest.approx(0.5, abs=0.01)
    assert partner[0][1] <= HBOND_DISTANCE_NM


@pytest.mark.parametrize("direction, counts", [
    ((0.0, 1.0, 0.0), True),     # O-H points at the acceptor: D-H...A = 180
    ((0.5, 0.866, 0.0), True),   # 30 degrees off the axis: D-H...A = 137.6, still a bond
    ((1.0, 1.0, 0.0), False),    # 45 degrees off: D-H...A = 118.8, just under 120
    ((1.0, 0.0, 0.0), False),    # perpendicular: D-H...A = 107.7
    ((0.0, -1.0, 0.0), False),   # pointing away: D-H...A = 0
])
def test_the_angle_criterion_rejects_a_hydrogen_not_pointing_at_the_partner(direction, counts):
    """In reach is not bonded. A 60-degree floor once let one water hold six bonds."""
    partner = np.array([[0.0, 0.30, 0.0]])
    spec = _spec(waters=1, polar=partner, polar_labels=["A:ASP73:OD1"])
    accumulator = HydrationAccumulator(spec=spec)
    for _ in range(20):
        accumulator.add_frame(_frame(spec, {0: np.zeros(3)}, polar=partner,
                                     hydrogen_direction=direction), None)

    bonds = accumulator.sites(occupancy_floor=0.5)[0]["hbonds"]

    assert bool(bonds) is counts


def test_a_site_imaged_across_the_box_is_still_one_site():
    """Chunks are wrapped molecule by molecule, so this is the realistic case."""
    spec = _spec(waters=1)
    box = np.diag([3.0, 3.0, 3.0])
    accumulator = HydrationAccumulator(spec=spec)
    for frame in range(FRAMES):
        position = np.zeros(3) if frame % 2 else np.array([3.0, 0.0, 0.0])  # same point, other image
        accumulator.add_frame(_frame(spec, {0: position}), box)

    sites = accumulator.sites(occupancy_floor=0.5)

    assert len(sites) == 1 and sites[0]["occupancy"] == pytest.approx(1.0)


def test_nearest_images_moves_points_to_the_image_nearest_the_anchor():
    box = np.diag([2.0, 2.0, 2.0])
    points = np.array([[1.9, 0.0, 0.0], [0.1, 0.0, 0.0]])
    moved = nearest_images(points, np.zeros(3), box)
    assert moved[0] == pytest.approx([-0.1, 0.0, 0.0])
    assert moved[1] == pytest.approx([0.1, 0.0, 0.0])


def test_site_motion_reports_deformation_and_drift_separately():
    """A pocket that slides but holds its shape must not read as deformed."""
    reference = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]])
    spec = _spec(waters=1)
    spec.site_heavy = np.arange(3, 7)       # past the water's O and H
    spec.site_reference = reference
    accumulator = HydrationAccumulator(spec=spec)
    shift = np.array([0.05, 0.0, 0.0])
    for _ in range(10):
        xyz = np.full((7, 3), 99.0)
        xyz[0] = np.zeros(3)
        xyz[3:7] = reference + shift        # rigid translation, no internal change
        accumulator.add_frame(xyz, None)

    motion = accumulator.site_motion()

    assert motion["deformation_nm_max"] == pytest.approx(0.0, abs=1e-6)
    assert motion["drift_nm_max"] == pytest.approx(0.05, abs=1e-6)


def test_build_hydration_spec_needs_water_in_the_recorded_atoms(trp_cage):
    """The 'solute' recording is the likely mistake, and it must not pass silently."""
    from app.defaults import resolve
    from app.prep import prepare

    params = resolve({"solvent": {"model": "explicit"}})
    prepared = prepare(trp_cage, params)
    positions = np.array(prepared.positions.value_in_unit_system(
        __import__("openmm").unit.md_unit_system))
    center = positions[prepared.solute_indices].mean(axis=0)

    spec = build_hydration_spec(prepared.topology, positions, center, 0.8)
    assert len(spec.water_o) > 0 and spec.water_h.shape[1] == 2
    assert len(spec.polar_heavy) == len(spec.polar_labels) > 0

    with pytest.raises(ValueError, match="trajectory_atoms"):
        build_hydration_spec(prepared.solute_topology,
                             positions[prepared.solute_indices], center, 0.8)


def test_ions_are_solvent_and_are_not_part_of_the_site(trp_cage):
    """An unrestrained ion counted as site protein read as a 5.8 A deformation."""
    import numpy as np

    from app.defaults import resolve
    from app.prep import SOLVENT_IONS, prepare

    params = resolve({"solvent": {"model": "explicit"}})
    prepared = prepare(trp_cage, params)
    positions = np.array(prepared.positions.value_in_unit_system(
        __import__("openmm").unit.md_unit_system))
    atoms = list(prepared.topology.atoms())
    center = positions[prepared.solute_indices].mean(axis=0)

    # A radius wide enough to reach some of the box's ions.
    spec = build_hydration_spec(prepared.topology, positions, center, 2.0)

    names = {atoms[i].residue.name for i in spec.site_heavy}
    assert not (names & set(SOLVENT_IONS)), f"ions leaked into the site: {names & set(SOLVENT_IONS)}"
    assert not ({atoms[i].residue.name for i in spec.polar_heavy} & set(SOLVENT_IONS))
    assert atoms[spec.anchor].residue.name not in SOLVENT_IONS


def test_production_restraint_holds_the_solute(trp_cage):
    """The MDsm counterpart of the MDeq restraint test: strength set, zero at reference."""
    import openmm
    from openmm import unit

    from app.defaults import resolve, resolve_production
    from app.prep import load_prepared, prepare

    system_pdb = _equilibrated_system(trp_cage, resolve)
    params = resolve_production({"production": {
        "restraint": "heavy_solute", "restraint_k_kj_mol_nm2": 500.0,
        "duration_ns": 0.004, "chunk_ns": 0.004, "checkpoint_interval_ns": 0.004,
        "trajectory_interval_ps": 0.04, "state_data_interval_ps": 0.04,
    }})
    prepared = load_prepared(system_pdb, params, seed=1, barostat=True)

    restraint = next((f for f in prepared.system.getForces()
                      if f.getName() == "restraint_heavy_solute"), None)
    assert restraint is not None, "production asked for a restraint and must get the force"
    assert restraint.getNumParticles() == len(prepared.restraint_atoms["heavy_solute"])

    integrator = openmm.LangevinMiddleIntegrator(300, 1, 0.002)
    simulation = openmm.app.Simulation(prepared.topology, prepared.system, integrator,
                                       openmm.Platform.getPlatformByName("CPU"))
    simulation.context.setPositions(prepared.positions)
    simulation.context.setParameter("restraint_heavy_k", 500.0)
    index = next(i for i, f in enumerate(prepared.system.getForces())
                 if f.getName() == "restraint_heavy_solute")
    prepared.system.getForce(index).setForceGroup(31)
    simulation.context.reinitialize(preserveState=True)
    energy = simulation.context.getState(getEnergy=True, groups={31}).getPotentialEnergy()
    assert energy.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(0.0, abs=1e-6)


def test_production_without_a_restraint_adds_no_force(trp_cage):
    from app.defaults import resolve, resolve_production
    from app.prep import load_prepared

    system_pdb = _equilibrated_system(trp_cage, resolve)
    params = resolve_production({"production": {
        "duration_ns": 0.004, "chunk_ns": 0.004, "checkpoint_interval_ns": 0.004,
        "trajectory_interval_ps": 0.04, "state_data_interval_ps": 0.04,
    }})
    prepared = load_prepared(system_pdb, params, seed=1, barostat=True)

    assert not any(f.getName().startswith("restraint_") for f in prepared.system.getForces())


def test_a_restraint_needs_a_strength():
    from app.defaults import resolve_production

    with pytest.raises(ValueError, match="restraint_k_kj_mol_nm2"):
        resolve_production({"production": {"restraint": "heavy_solute"}})


def test_hydration_needs_a_centre():
    from app.defaults import resolve_production

    with pytest.raises(ValueError, match="center_nm"):
        resolve_production({"production": {"hydration": {"enabled": True}}})


def _equilibrated_system(trp_cage: str, resolve) -> str:
    """An MDsm's input: the whole prepared system as PDB, the way an MDeq writes it."""
    import io

    from openmm.app import PDBFile

    from app.prep import prepare

    params = resolve({"solvent": {"model": "explicit"}})
    prepared = prepare(trp_cage, params)
    prepared.topology.setPeriodicBoxVectors(prepared.topology.getPeriodicBoxVectors())
    handle = io.StringIO()
    PDBFile.writeFile(prepared.topology, prepared.positions, handle)
    return handle.getvalue()


def test_a_centre_given_against_the_wrapped_system_is_carried_into_the_run():
    """system.pdb is written wrapped and the run starts unwrapped. When wrapping
    moved the protein by a box vector, the centre used as given sat a box-length
    from the pocket and the map came back empty -- one BRD4 bromodomain of two."""
    from app.analysis import carry_center

    rng = np.random.default_rng(3)
    start = rng.uniform(0.0, 3.0, (200, 3))
    lattice = np.array([6.4, 6.4, 0.0])
    wrapped = start - lattice
    wrapped[150:] = start[150:]                     # the water was not moved
    centre_in_file = wrapped[:150].mean(axis=0)
    centre, shift = carry_center(centre_in_file, wrapped, start, np.arange(150), 1.5)
    np.testing.assert_allclose(shift, lattice, atol=1e-9)
    np.testing.assert_allclose(centre, start[:150].mean(axis=0), atol=1e-9)


def test_an_unwrapped_system_needs_no_shift():
    from app.analysis import carry_center

    positions = np.random.default_rng(4).uniform(0.0, 3.0, (50, 3))
    centre, shift = carry_center(positions.mean(axis=0), positions, positions, np.arange(50), 2.0)
    np.testing.assert_allclose(shift, 0.0)
    np.testing.assert_allclose(centre, positions.mean(axis=0))


def test_residue_map_remarks_round_trip_and_preserve_hydration_partner_numbering():
    from openmm.app import Element, Topology

    from app.analysis import build_hydration_spec
    from app.prep import format_residue_map_remarks, parse_residue_map_remarks

    orig_map = {0: ("B", "242", "A"), 1: ("B", "255", "")}
    remarks = format_residue_map_remarks(orig_map)
    assert "REMARK 400 AEVOM_RESMAP" in remarks
    assert parse_residue_map_remarks(remarks + "\nEND\n") == orig_map

    top = Topology()
    ch = top.addChain("A")
    res0 = top.addResidue("TYR", ch, id="1")
    top.addAtom("OH", Element.getBySymbol("O"), res0)
    res1 = top.addResidue("ALA", ch, id="2")
    top.addAtom("N", Element.getBySymbol("N"), res1)
    ch_w = top.addChain("W")
    w = top.addResidue("HOH", ch_w, id="3")
    o = top.addAtom("O", Element.getBySymbol("O"), w)
    h1 = top.addAtom("H1", Element.getBySymbol("H"), w)
    h2 = top.addAtom("H2", Element.getBySymbol("H"), w)
    top.addBond(o, h1)
    top.addBond(o, h2)

    positions_nm = np.array([
        [0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.1, 0.25, 0.0],
        [0.15, 0.30, 0.0],
        [0.05, 0.30, 0.0],
    ])
    spec = build_hydration_spec(
        top, positions_nm, center_nm=np.array([0.1, 0.1, 0.0]), radius_nm=0.6, residue_map=orig_map
    )
    assert "B:TYR242A:OH" in spec.polar_labels
    assert "B:ALA255:N" in spec.polar_labels

