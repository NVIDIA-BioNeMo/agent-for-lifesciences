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

"""Can the docking protocol find a pose it already knows the answer to?

Self-docking: each compound goes back into the structure it was solved in, with
the box on its own crystal position, and the result is compared to the crystal
pose. Redocking is conventionally called successful below 2.0 A.

This exists because a selectivity delta is computed from two poses, and a delta
from poses that are not the binding mode is noise whatever the scoring function
does. Running this first says which of the two to work on, and it is a far
better inner loop for tuning than the selectivity sign is: every compound has a
known answer, the metric is continuous, and one receptor is involved instead of
two.

    REDIS_URL=... VINA_SERVICE_URL=... RDKIT_SERVICE_URL=... \\
    python3 scripts/selectivity_pose_recovery.py assets/cache7/controls.json

Each controls entry needs a `structure` naming the file the compound was solved
in, alongside the fields the acceptance test already reads. RMSD is computed in
the rdkit container, since RDKit is deliberately absent from the devcontainer.

`--size` and `--exhaustiveness` override the workflow's frozen protocol, which
is the point: this is the harness for deciding what that protocol should be.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from api.graph import tools as graph_tools  # noqa: E402
from api.graph.workflows.pocket import (  # noqa: E402
    ligand_center,
    parse_structure,
    receptor_pdb,
    residue_key,
    shared_waters,
)
from api.graph.workflows.selectivity import PROTOCOL, _embed, _run_tool  # noqa: E402
from api.storage.memory import InMemoryDataArtifactRepository  # noqa: E402
from api.storage.scoped import SessionScopedStorage  # noqa: E402
from api.storage.service import DataStorageService  # noqa: E402

# Resolved from the compose project rather than hardcoded: the project was
# renamed from "aevom-smdd" to "aevom" and these names silently stopped
# existing, which surfaces as a docker error in the middle of a run rather
# than as anything that names the cause.
def _container(service: str) -> str:
    env = os.environ.get(f"{service.upper()}_CONTAINER")
    if env:
        return env
    found = subprocess.run(
        ["docker", "compose", "ps", "--format", "{{.Name}}", service],
        capture_output=True, text=True, cwd=str(REPO),
    ).stdout.strip().splitlines()
    if not found:
        raise SystemExit(
            f"The {service} service is not running. Start it with "
            f"`docker compose up -d {service}`, or name the container "
            f"explicitly with {service.upper()}_CONTAINER."
        )
    return found[0]


RDKIT_CONTAINER = _container("rdkit")
VINA_CONTAINER = _container("vina")
SUCCESS_RMSD = 2.0

# Both molecules are read with bond orders normalised against the SMILES, because
# the crystal copy is perceived from coordinates and the docked copy is built
# from the SMILES, and the two perceptions disagree often enough that an
# unnormalised comparison simply fails to find an atom mapping. CalcRMS is the
# number that matters -- it compares the two where they actually sit. GetBestRMS
# superposes first, so it reports only how well the internal geometry was
# reproduced, and a large gap between the two means the conformer was fine and
# the placement was not.
_RMSD_SOURCE = '''
import sys
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign

ref_path, probe_path, smiles = sys.argv[1], sys.argv[2], sys.argv[3]
template = Chem.MolFromSmiles(smiles)


def load(path):
    mol = Chem.MolFromMolFile(path, sanitize=False)
    if mol is None:
        print("PARSE_FAILED", path)
        return None
    mol = Chem.RemoveHs(mol, sanitize=False)
    try:
        return AllChem.AssignBondOrdersFromTemplate(template, mol)
    except Exception as exc:
        print("TEMPLATE_FAILED", path, type(exc).__name__)
        return None


ref, probe = load(ref_path), load(probe_path)
if ref is not None and probe is not None:
    print("ATOMS %d" % ref.GetNumAtoms())
    print("RMSD %.2f" % rdMolAlign.CalcRMS(probe, ref))
    print("RMSD_SUPERPOSED %.2f" % rdMolAlign.GetBestRMS(Chem.Mol(probe), Chem.Mol(ref)))
'''


def run(*command: str) -> str:
    return subprocess.run(
        command, capture_output=True, text=True, check=True
    ).stdout


# --------------------------------------------------------------------------
# Choosing which waters to keep
# --------------------------------------------------------------------------
#
# Not all of them. These files carry 476 to 773 waters each; handing the lot to
# the receptor fills the pocket and leaves the ligand nowhere to go. The ones
# worth keeping are the structurally bound ones -- the same water, in the same
# place, in every structure of the site -- which is a question the three
# co-crystals can answer between them rather than a judgement call.

WATER_RESNAMES = {"HOH", "WAT", "H2O"}

# How close two waters must sit, once the structures are superposed, to be the
# same water. Comfortably inside a hydrogen bond and wider than the coordinate
# error of structures at this resolution.
WATER_AGREEMENT = 1.5

# How far from the solved ligand a water still counts as part of the site.
WATER_POCKET_RADIUS = 5.0


def _waters(model: Any) -> list:
    """Every water, from every chain.

    Deliberately not restricted to the protein's chain: all three CACHE #7
    files put their waters in a chain of their own (S, and F as well in
    cmp21), so filtering by the protein chain finds none of them.
    """
    return [
        residue
        for chain in model
        for residue in chain
        if residue.get_resname().strip().upper() in WATER_RESNAMES
    ]


def _superpose(mobile: Any, reference: Any, chain_m: str, chain_r: str):
    """Rotation and translation carrying the mobile frame onto the reference.

    On the backbone at shared residue numbers, which is available because
    these entries share a numbering -- the same fact `pocket.compare_linings`
    checks before it pairs positions by number.
    """
    from Bio.PDB import Superimposer

    from api.graph.workflows.pocket import residue_types

    shared = set(residue_types(mobile, chain_m)) & set(residue_types(reference, chain_r))

    def alphas(model, chain):
        return {
            r.id[1]: r["CA"]
            for ch in model
            if ch.id == chain
            for r in ch
            if r.id[0] == " " and r.id[1] in shared and "CA" in r
        }

    mobile_ca, reference_ca = alphas(mobile, chain_m), alphas(reference, chain_r)
    common = sorted(set(mobile_ca) & set(reference_ca))
    if len(common) < 50:
        raise SystemExit(
            f"Only {len(common)} backbone atoms in common; cannot superpose."
        )
    superimposer = Superimposer()
    superimposer.set_atoms(
        [reference_ca[n] for n in common], [mobile_ca[n] for n in common]
    )
    return superimposer.rotran, superimposer.rms, len(common)


def conserved_waters(entries: list[dict], base: Path) -> dict[str, set]:
    """Waters present in every structure, near the site, per structure.

    The first entry is the frame everything is compared in. A water of the
    reference counts as conserved when every other structure, once superposed,
    has one within `WATER_AGREEMENT` of it; the match in each structure is what
    that structure then keeps, in its own coordinates.
    """
    import numpy as np

    from api.graph.workflows.pocket import ligand_center, parse_structure

    def ligand_atoms(model, entry, chain):
        return np.array([
            a.coord
            for ch in model
            if ch.id == chain
            for r in ch
            if r.get_resname().strip() == entry.get("pocket_ligand", "LIG")
            for a in r
        ])

    def site_waters_of(model, entry, chain):
        ligand = ligand_atoms(model, entry, chain)
        found = []
        for water in _waters(model):
            coords = np.array([a.coord for a in water])
            gap = np.linalg.norm(
                coords[:, None, :] - ligand[None, :, :], axis=-1
            ).min()
            if gap <= WATER_POCKET_RADIUS:
                found.append((water, coords.mean(axis=0)))
        return found

    loaded = []
    for entry in entries:
        path = base / entry["structure"]
        model = parse_structure(path.read_text(), entry["name"])
        chain = entry.get("chain", "A")
        loaded.append((entry, path, model, chain, site_waters_of(model, entry, chain)))

    # The best-hydrated structure defines the candidate positions. Taking the
    # first entry instead would cap the answer at whatever that one happened to
    # have modelled, which is a property of its refinement and not of the site.
    loaded.sort(key=lambda row: len(row[4]), reverse=True)
    _, ref_path, ref_model, ref_chain, site_waters = loaded[0]

    print(
        f"reference {ref_path.name}: {len(site_waters)} waters within "
        f"{WATER_POCKET_RADIUS:.0f} A of the solved ligand"
    )

    # Every other structure's waters, moved into the reference frame.
    others = []
    for entry, path, model, chain, _ in loaded[1:]:
        (rotation, translation), rms, n = _superpose(
            model, ref_model, chain, ref_chain
        )
        print(
            f"  superposed {path.name} on {ref_path.name}: {n} CA atoms, "
            f"backbone RMSD {rms:.2f} A"
        )
        positions = []
        for water in _waters(model):
            own = np.array([a.coord for a in water]).mean(axis=0)
            positions.append((water, own, np.dot(own, rotation) + translation))
        others.append((path.name, positions))

    keep: dict[str, set] = {ref_path.name: set()}
    for name, _ in others:
        keep[name] = set()

    for water, centre in site_waters:
        partners = []
        for name, positions in others:
            nearest, distance = None, None
            for other, _own, moved in positions:
                gap = float(np.linalg.norm(moved - centre))
                if distance is None or gap < distance:
                    nearest, distance = other, gap
            if distance is None or distance > WATER_AGREEMENT:
                partners = []
                break
            partners.append((name, nearest))
        if not partners:
            continue
        # residue_key, not get_full_id. PDBIO.set_structure re-parents the
        # model into a fresh structure and the full id changes underneath
        # the key, so nothing matched and receptor_pdb wrote no waters at
        # all -- `--waters conserved` was silently docking dry. That is the
        # exact failure residue_key's docstring warns about, and its only
        # symptom was a hydration line claiming waters that were not there.
        keep[ref_path.name].add(residue_key(water))
        for name, other in partners:
            keep[name].add(residue_key(other))

    print(
        f"  {len(keep[ref_path.name])} of them are present in every structure\n"
    )
    return keep


async def prepare_wet_receptor(pdb_text: str) -> str:
    """PDBQT with the waters left in, from the vina service.

    Through `/prepare-receptor` rather than `/dock-auto`, because dock-auto
    hardcodes `remove_water=True` and `DockAutoRequest` has no field to say
    otherwise. Dock-auto does skip preparation when handed a PDBQT, so a
    receptor prepared here reaches the docking run with its waters intact
    without any change to the service.
    """
    import httpx

    base = os.environ.get("VINA_SERVICE_URL", "http://vina:8000").split(",")[0]
    async with httpx.AsyncClient(timeout=180.0) as client:
        response = await client.post(
            f"{base.rstrip('/')}/prepare-receptor",
            json={
                "pdb_content": pdb_text,
                "remove_water": False,
                "remove_heteroatoms": False,
            },
        )
        response.raise_for_status()
        payload = response.json()
    if not payload.get("success"):
        raise SystemExit(f"Wet receptor preparation failed: {payload.get('error')}")
    return payload["pdbqt"]


def crystal_ligand(path: Path, chain: str, resname: str) -> str:
    """The solved ligand, one altloc of it, as a PDB fragment."""
    kept = []
    for line in path.read_text().splitlines(True):
        if not line.startswith("HETATM"):
            continue
        if line[17:20].strip() != resname or line[21] != chain:
            continue
        if line[16] not in (" ", "A"):
            continue
        kept.append(line[:16] + " " + line[17:])
    return "".join(kept) + "END\n"


def docked_ligand(complex_pdb: str, chain: str = "Z") -> str:
    """vina_dock writes the pose into its own chain of the returned complex."""
    kept = [
        line
        for line in complex_pdb.splitlines(True)
        if line.startswith(("ATOM", "HETATM")) and len(line) > 21 and line[21] == chain
    ]
    return "".join(kept) + "END\n"


def to_sdf(pdb_text: str, tag: str) -> str:
    """PDB fragment to SDF, via Open Babel, landing in the rdkit container."""
    local = Path(f"/tmp/{tag}.pdb")
    local.write_text(pdb_text)
    run("docker", "cp", str(local), f"{VINA_CONTAINER}:/tmp/{tag}.pdb")
    run("docker", "exec", VINA_CONTAINER, "obabel", "-ipdb", f"/tmp/{tag}.pdb",
        "-osdf", "-O", f"/tmp/{tag}.sdf")
    run("docker", "cp", f"{VINA_CONTAINER}:/tmp/{tag}.sdf", f"/tmp/{tag}.sdf")
    run("docker", "cp", f"/tmp/{tag}.sdf", f"{RDKIT_CONTAINER}:/tmp/{tag}.sdf")
    return f"/tmp/{tag}.sdf"


async def redock(
    entry: dict,
    base: Path,
    storage,
    protocol: dict,
    kept_waters: set | None = None,
) -> dict:
    path = base / entry["structure"]
    chain = entry.get("chain", "A")
    resname = entry.get("pocket_ligand", "LIG")

    model = parse_structure(path.read_text(), entry["name"])
    centre = ligand_center(model, resname, chain)

    if kept_waters:
        pdbqt = await prepare_wet_receptor(receptor_pdb(model, kept_waters))
        receptor = await storage.store(
            "pdbqt",
            pdbqt.encode(),
            description=f"{path.name} with {len(kept_waters)} waters",
        )
    else:
        receptor = await storage.store(
            "pdb", receptor_pdb(model).encode(), description=f"{path.name} apo"
        )

    embedded = await _embed(entry["smiles"])
    if "error" in embedded:
        return {"name": entry["name"], "error": embedded["error"]}
    ligand = await storage.store(
        "sdf", embedded["sdf"].encode(), description=f"{entry['name']} conformer"
    )

    result = await _run_tool("vina_dock", {
        "receptor_pdb_ref": receptor,
        "ligand_sdf_ref": ligand,
        "center_x": centre.x,
        "center_y": centre.y,
        "center_z": centre.z,
        "size_x": protocol["size_x"],
        "size_y": protocol["size_y"],
        "size_z": protocol["size_z"],
        "exhaustiveness": protocol["exhaustiveness"],
        "description": f"{entry['name']} self-docked",
    })
    from api.tools.base import ContentType

    if result.content_type == ContentType.ERROR:
        return {"name": entry["name"], "error": str(result.data)}

    complex_pdb = (await storage.retrieve(str(result.data))).decode()
    tag = entry["name"].replace(" ", "_")
    reference = to_sdf(crystal_ligand(path, chain, resname), f"{tag}_xtal")
    probe = to_sdf(docked_ligand(complex_pdb), f"{tag}_docked")

    Path("/tmp/_rmsd.py").write_text(_RMSD_SOURCE)
    run("docker", "cp", "/tmp/_rmsd.py", f"{RDKIT_CONTAINER}:/tmp/_rmsd.py")
    measured = run("docker", "exec", RDKIT_CONTAINER, "python", "/tmp/_rmsd.py",
                   reference, probe, entry["smiles"])

    row = {
        "name": entry["name"],
        "structure": path.name,
        "score": (result.metadata or {}).get("affinity_kcal_mol"),
    }
    tokens = measured.split()
    for key, label in (("rmsd", "RMSD"), ("rmsd_superposed", "RMSD_SUPERPOSED")):
        if label in tokens:
            row[key] = float(tokens[tokens.index(label) + 1])
    if "rmsd" not in row:
        row["error"] = measured.strip() or "RMSD could not be computed"
    return row


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controls", type=Path)
    parser.add_argument("--size", type=float, default=PROTOCOL["size_x"])
    parser.add_argument(
        "--exhaustiveness", type=int, default=PROTOCOL["exhaustiveness"]
    )
    parser.add_argument(
        "--waters",
        choices=("none", "conserved"),
        default="none",
        help=(
            "none: strip every water, as the workflow does today. conserved: "
            "keep the waters that sit in the same place in every structure of "
            "the site, which CACHE says mediate key interactions here."
        ),
    )
    args = parser.parse_args()

    protocol = {
        "size_x": args.size,
        "size_y": args.size,
        "size_z": args.size,
        "exhaustiveness": args.exhaustiveness,
    }
    controls = json.loads(args.controls.read_text())
    base = args.controls.resolve().parent

    storage = SessionScopedStorage(
        DataStorageService(repository=InMemoryDataArtifactRepository()), "sess_pose"
    )
    graph_tools._graph_storage_ctx.set(storage)
    graph_tools._graph_session_id_ctx.set("sess_pose")
    graph_tools._graph_request_id_ctx.set("req_pose")

    usable = [e for e in controls["controls"] if e.get("structure")]
    print(
        f"box {args.size:.0f} A, exhaustiveness {args.exhaustiveness}, "
        f"waters {args.waters}\n"
    )

    keep: dict[str, set] = {}
    if args.waters == "conserved":
        keep = conserved_waters(usable, base)

    print(f"{'compound':14} {'structure':22} {'score':>7} {'RMSD':>6} {'sup.':>6}")

    rows = []
    for entry in usable:
        row = await redock(
            entry, base, storage, protocol, keep.get(entry["structure"])
        )
        rows.append(row)
        if "error" in row:
            print(f"{row['name']:14} {row.get('structure',''):22} {row['error'][:40]}")
            continue
        print(
            f"{row['name']:14} {row['structure']:22} {row['score']:>7.2f} "
            f"{row['rmsd']:>6.2f} {row['rmsd_superposed']:>6.2f}"
        )

    recovered = [r for r in rows if r.get("rmsd", 99) <= SUCCESS_RMSD]
    print(
        f"\n{len(recovered)}/{len(rows)} poses recovered within "
        f"{SUCCESS_RMSD:.1f} A."
    )
    if len(recovered) < len(rows):
        print(
            "A pose this far off is not the binding mode, so a selectivity "
            "delta computed from it is measuring placement error rather than "
            "selectivity."
        )
    if args.waters == "none":
        print(
            "\nRun again with --waters conserved before concluding anything. "
            "On the CACHE #7 controls two conserved waters take compound 21 "
            "from 4.8 A to 1.8 and compound 47 from 7.6 A to 2.0; dry, neither "
            "is anywhere near its own crystal pose. On nine BET co-crystals "
            "the same switch moves 2 of 9 poses to 6 of 9.\n"
            "Then try --size. Box size was recorded here as a settled "
            "negative, on the CACHE pocket where 22 A and 16 A agree to "
            "within 0.05 A -- but that was measured dry, and on BET, wet, it "
            "is the second-largest effect after water: 9 of 9 at 14 and 16 A "
            "against 7 of 9 at 22. Too small is worse than too large, and "
            "the floor is the ligand's own longest dimension."
        )
    return 0 if len(recovered) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
