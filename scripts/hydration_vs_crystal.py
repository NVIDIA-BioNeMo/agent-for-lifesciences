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

"""Does an MD hydration map put water where the crystal has it?

The measurement Rudling, Orro and Carlsson reported (J. Chem. Inf. Model. 2018,
58, 350): the fraction of crystallographic binding-site waters that have a
hydration site within 1 A. They found 73% with the ligand present in the
simulation and 58% without it; 91% and 77% for the bridging waters alone.

The map is from a run that never saw these waters -- every water and the
ligand were stripped before it started -- so this is a genuine prediction.

    python3 scripts/hydration_vs_crystal.py CRYSTAL.pdb LIGAND hydration_sites.json system.pdb
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from api.graph.workflows import hydration as H  # noqa: E402
from api.graph.workflows.pocket import parse_structure, waters  # noqa: E402

AGREEMENT_A = 1.0     # Rudling counts a crystal water predicted within 1 A
SITE_RADIUS_A = 8.0   # the region the map covers
BRIDGING_A = 3.3      # a water H-bonded to both protein and ligand

def _coords(residue) -> np.ndarray:
    return np.array([a.coord for a in residue if a.element != "H"], dtype=float)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crystal")
    parser.add_argument("ligand", help="residue name of the co-crystallised ligand")
    parser.add_argument("sites", help="hydration_sites.json from the apo run")
    parser.add_argument("system", help="the simulated system the sites are reported in")
    args = parser.parse_args()

    crystal = parse_structure(Path(args.crystal).read_text())
    system = parse_structure(H.protein_only(Path(args.system).read_text()))
    report = H.load_sites(Path(args.sites).read_text())

    ligand = np.concatenate([_coords(r) for r in crystal.get_residues()
                             if r.get_resname() == args.ligand])
    center = ligand.mean(axis=0)
    polar = np.array([a.coord for a in crystal.get_atoms()
                      if a.element in ("N", "O") and a.get_parent().id[0] == " "], dtype=float)
    ligand_polar = np.concatenate([
        np.array([a.coord for a in r if a.element in ("N", "O")], dtype=float).reshape(-1, 3)
        for r in crystal.get_residues() if r.get_resname() == args.ligand])

    site_waters = []
    for water in waters(crystal):
        o = _coords(water).mean(axis=0)
        if np.linalg.norm(o - center) > SITE_RADIUS_A:
            continue
        # Rudling's binding-site water: within 4 A of both the ligand and the protein.
        near_ligand = np.linalg.norm(ligand - o, axis=1).min() <= 4.0
        near_protein = np.linalg.norm(polar - o, axis=1).min() <= 4.0
        if not (near_ligand and near_protein):
            continue
        bridging = (np.linalg.norm(polar - o, axis=1).min() <= BRIDGING_A
                    and len(ligand_polar) and np.linalg.norm(ligand_polar - o, axis=1).min() <= BRIDGING_A)
        site_waters.append((o, bool(bridging)))

    transform = H.pocket_transform(system, crystal, around=center)
    sites = report["sites"]
    centers = transform.apply(np.array([s["center_a"] for s in sites], dtype=float).reshape(-1, 3))
    occupancy = np.array([s["occupancy"] for s in sites], dtype=float)
    kept = {d.index for d in H.filter_sites(sites) if d.kept}
    kept_mask = np.array([s["index"] in kept for s in sites], dtype=bool)

    print(f"{args.crystal}: {len(site_waters)} binding-site crystal waters "
          f"({sum(b for _, b in site_waters)} bridging); {len(sites)} MD sites; "
          f"fit {transform.rms:.2f} A on {transform.atoms} {transform.scope} CA")
    print(f"site deformation during the run: {report.get('site_motion_a')}")

    def recovered(mask: np.ndarray, which) -> str:
        chosen = centers[mask]
        rows = [w for w in site_waters if which(w)]
        if not rows:
            return "n/a"
        hit = sum(1 for o, _ in rows
                  if len(chosen) and np.linalg.norm(chosen - o, axis=1).min() <= AGREEMENT_A)
        return f"{hit}/{len(rows)} ({100 * hit / len(rows):.0f}%)"

    everything = np.ones(len(sites), dtype=bool)
    print(f"\n{'MD sites used':<28} {'all waters':>14} {'bridging':>12}")
    for label, mask in (("every site in the map", everything),
                        ("occupancy >= 0.5", occupancy >= 0.5),
                        ("occupancy >= 0.8", occupancy >= 0.8),
                        ("kept by the defaults", kept_mask)):
        print(f"{label:<28} {recovered(mask, lambda w: True):>14} "
              f"{recovered(mask, lambda w: w[1]):>12}  (n={int(mask.sum())})")

    print("\nRudling's apo numbers, for comparison: 58% of binding-site waters, "
          "77% of bridging ones.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
