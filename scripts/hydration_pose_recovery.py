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

"""Does MD-derived water help docking where crystallography has none?

`selectivity_pose_recovery.py` answers this for waters two co-crystals agree
on. The rungs it cannot answer it for are the ones with no site water in the
file at all -- CDK9's 3BLQ at 2.90 A, CA IX -- which is where a simulation is
the only source. This docks a structure's own anchor ligand back into it, dry
and then with the waters a restrained apo run put there, and compares both to
the crystal pose.

Self-docking on purpose: the compound was solved in this structure, the box is
on its own crystal position, and the answer is known. A method that cannot
pass this does not get to be read on anything harder.

    REDIS_URL=... VINA_SERVICE_URL=... RDKIT_SERVICE_URL=... \\
    python3 scripts/hydration_pose_recovery.py \\
        assets/paralog/structures/3BLQ.pdb ATP A \\
        /tmp/cdk/hydration_sites.json /tmp/cdk/system.pdb
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "scripts"))

import selectivity_pose_recovery as S  # noqa: E402

from api.graph.workflows import hydration as H  # noqa: E402
from api.graph.workflows.pocket import (  # noqa: E402
    PocketCenter,
    ligand_center,
    parse_structure,
    receptor_pdb,
)


async def dock(entry, receptor_pdb_text, centre, protocol, storage, label):
    """One self-docking run against a given receptor, returning its RMSD row."""
    from api.tools.base import ContentType

    receptor = await storage.store("pdb", receptor_pdb_text.encode(),
                                   description=f"{entry['name']} {label}")
    embedded = await S._embed(entry["smiles"])
    if "error" in embedded:
        return {"label": label, "error": embedded["error"]}
    ligand = await storage.store("sdf", embedded["sdf"].encode(),
                                 description=f"{entry['name']} conformer")
    result = await S._run_tool("vina_dock", {
        "receptor_pdb_ref": receptor, "ligand_sdf_ref": ligand,
        "center_x": centre.x, "center_y": centre.y, "center_z": centre.z,
        "size_x": protocol["size_x"], "size_y": protocol["size_y"], "size_z": protocol["size_z"],
        "exhaustiveness": protocol["exhaustiveness"], "remove_water": False,
        "description": f"{entry['name']} self-docked ({label})",
    })
    if result.content_type == ContentType.ERROR:
        return {"label": label, "error": str(result.data)}
    complex_pdb = (await storage.retrieve(str(result.data))).decode()
    tag = f"{entry['name']}_{label}".replace(" ", "_")
    reference = S.to_sdf(S.crystal_ligand(entry["path"], entry["chain"], entry["resname"]), f"{tag}_xtal")
    probe = S.to_sdf(S.docked_ligand(complex_pdb), f"{tag}_docked")
    Path("/tmp/_rmsd.py").write_text(S._RMSD_SOURCE)
    S.run("docker", "cp", "/tmp/_rmsd.py", f"{S.RDKIT_CONTAINER}:/tmp/_rmsd.py")
    measured = S.run("docker", "exec", S.RDKIT_CONTAINER, "python", "/tmp/_rmsd.py",
                     reference, probe, entry["smiles"])
    row = {"label": label, "score": (result.metadata or {}).get("affinity_kcal_mol")}
    tokens = measured.split()
    for key, name in (("rmsd", "RMSD"), ("rmsd_superposed", "RMSD_SUPERPOSED")):
        if name in tokens:
            row[key] = float(tokens[tokens.index(name) + 1])
    if "rmsd" not in row:
        row["error"] = measured.strip() or "RMSD could not be computed"
    return row


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure")
    parser.add_argument("resname", help="the anchor ligand solved in this structure")
    parser.add_argument("chain")
    parser.add_argument("sites", help="hydration_sites.json from the apo run")
    parser.add_argument("system", help="the simulated system the sites are in")
    parser.add_argument("--smiles", default=None, help="the anchor's SMILES (default: from the CCD)")
    parser.add_argument("--size", type=float, default=None)
    parser.add_argument("--exhaustiveness", type=int, default=None)
    parser.add_argument("--min-occupancy", type=float, default=H.DEFAULT_MIN_OCCUPANCY)
    parser.add_argument("--min-hbonds", type=int, default=H.DEFAULT_MIN_HBONDS)
    args = parser.parse_args()

    path = Path(args.structure)
    model = parse_structure(path.read_text())
    system = parse_structure(H.protein_only(Path(args.system).read_text()))
    report = H.load_sites(Path(args.sites).read_text())
    centre = ligand_center(model, args.resname, args.chain)

    smiles = args.smiles
    if not smiles:
        raise SystemExit(f"Pass --smiles for {args.resname}.")
    entry = {"name": f"{path.stem}_{args.resname}", "smiles": smiles,
             "path": path, "chain": args.chain, "resname": args.resname}

    protocol = dict(S.PROTOCOL)
    if args.size is not None:
        protocol.update(size_x=args.size, size_y=args.size, size_z=args.size)
    if args.exhaustiveness is not None:
        protocol["exhaustiveness"] = args.exhaustiveness

    outcome = H.conserved_waters(report, model, system,
                                 min_occupancy=args.min_occupancy, min_hbonds=args.min_hbonds)
    print(f"{path.name} / {args.resname}: {outcome['kept']} of {outcome['considered']} sites kept "
          f"(occupancy >= {args.min_occupancy:g}, >= {args.min_hbonds} bond(s)); fit {outcome['fit']}")
    for warning in outcome["warnings"]:
        print(f"  warning: {warning}")

    from api.graph import tools as graph_tools
    from api.storage.memory import InMemoryDataArtifactRepository
    from api.storage.scoped import SessionScopedStorage
    from api.storage.service import DataStorageService

    storage = SessionScopedStorage(
        DataStorageService(repository=InMemoryDataArtifactRepository()), "sess_hyd")
    graph_tools._graph_storage_ctx.set(storage)
    graph_tools._graph_session_id_ctx.set("sess_hyd")
    graph_tools._graph_request_id_ctx.set("req_hyd")

    rows = []
    rows.append(await dock(entry, receptor_pdb(model), centre, protocol, storage, "dry"))
    if outcome["kept"]:
        rows.append(await dock(entry, outcome["receptor_pdb"], centre, protocol, storage, "md-water"))

    print(f"\n{'receptor':<10} {'RMSD':>7} {'score':>8}")
    for row in rows:
        if "error" in row:
            print(f"{row['label']:<10} {'-':>7} {'-':>8}  {row['error'][:70]}")
        else:
            print(f"{row['label']:<10} {row['rmsd']:>7.2f} {row.get('score', float('nan')):>8.2f}")
    print("\nSuccess is RMSD <= 2.0 A. FINDINGS records 6.39 A for CDK9/ATP and "
          "5.10 A for CA IX/MUE, dry, at a 16 A box.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
