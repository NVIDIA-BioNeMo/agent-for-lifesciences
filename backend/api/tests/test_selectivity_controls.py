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

"""The acceptance test: can this pipeline call a known selective pair?

Everything in ``test_selectivity_workflow.py`` asserts that the measurement was
*made* correctly. None of it can say whether the result is right, because every
docking score there is a fixture. This file is the other half: real receptors,
real Vina, and compounds whose answer is already known.

For CACHE #7 those are the quinazolines shared with participants -- compounds 21
and 47 are selective for PGK2, compound 45 for PGK1 -- so a run that does not
reproduce their signs is not a pipeline that can find a new selective series.

Opt-in, for two reasons. The structures and SMILES are unpublished data shared
under the challenge terms and are not in this repository, and the run needs the
vina, rdkit and plip containers plus tens of minutes of CPU. Point
``AEVOM_SELECTIVITY_CONTROLS`` at a controls file and set
``AEVOM_LIVE_TESTS=1``:

    AEVOM_LIVE_TESTS=1 \\
    AEVOM_SELECTIVITY_CONTROLS=/path/to/cache7_controls.json \\
    pytest backend/api/tests/test_selectivity_controls.py -s

The controls file is JSON:

    {
      "target":  {"label": "PGK2", "pdb_path": "...", "pocket_ligand": "LIG"},
      "counter": {"label": "PGK1", "pdb_path": "...", "pocket_ligand": "LIG"},
      "controls": [
        {"name": "compound 21", "smiles": "...", "expect": "target"},
        {"name": "compound 47", "smiles": "...", "expect": "target"},
        {"name": "compound 45", "smiles": "...", "expect": "counter"}
      ]
    }

Each side takes either ``pdb_path`` (a local coordinate file, which is how CACHE
ships them) or ``pdb_id``. ``pocket_ligand`` is the residue name of the bound
ligand marking the cavity; give ``pocket_residues`` instead for an apo
structure, reading the numbers off that file.
"""

import json
import os
from pathlib import Path

import pytest
from api.graph.workflows.selectivity import (
    conformers_node,
    contacts_node,
    intake_node,
    paired_dock_node,
    render_report,
)
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService

SESSION = "sess_selectivity_controls"
CONTROLS_ENV = "AEVOM_SELECTIVITY_CONTROLS"

# A Vina score carries roughly a kcal/mol of uncertainty and a delta is a
# difference of two, so a delta smaller than this is not a call in either
# direction. Reported separately from a wrong call because the two mean
# different things: a wrong sign is a scoring function pointing backwards, a
# tie is one that cannot see the difference at all, and only the second is
# fixed by sampling harder.
#
# For scale, the challenge's own bar of 5-fold selectivity is about
# 0.95 kcal/mol and 20-fold is about 1.75, so a method that cannot resolve
# this band cannot resolve the thing being asked for either.
NOISE_BAND_KCAL = 1.5


def _controls_path() -> Path | None:
    raw = os.getenv(CONTROLS_ENV, "").strip()
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_file() else None


pytestmark = [
    pytest.mark.skipif(
        os.getenv("AEVOM_LIVE_TESTS") != "1" or _controls_path() is None,
        reason=(
            "acceptance test: set AEVOM_LIVE_TESTS=1 and point "
            f"{CONTROLS_ENV} at a controls file (see this module's docstring). "
            "Needs the vina, rdkit and plip containers."
        ),
    ),
    pytest.mark.asyncio,
]


@pytest.fixture
def controls_and_base():
    path = _controls_path()
    return json.loads(path.read_text(encoding="utf-8")), path.parent


@pytest.fixture
def storage():
    return SessionScopedStorage(
        DataStorageService(repository=InMemoryDataArtifactRepository()), SESSION
    )


@pytest.fixture
def bound_context(storage):
    """The ContextVars the parent graph would have left for the subgraph."""
    from api.graph import tools as graph_tools

    tokens = [
        graph_tools._graph_storage_ctx.set(storage),
        graph_tools._graph_session_id_ctx.set(SESSION),
        graph_tools._graph_request_id_ctx.set("req_selectivity_controls"),
    ]
    yield storage
    for token in reversed(tokens):
        token.var.reset(token)


async def _as_side(spec: dict, storage, base: Path) -> dict:
    """Turn one controls-file entry into workflow input.

    A local coordinate file is stored as an artifact first, because that is the
    only form the workflow takes besides a PDB id, and CACHE ships files.
    Relative paths resolve against the controls file rather than the working
    directory, so a checked-in controls file works from anywhere.
    """
    side = {
        "label": spec["label"],
        "pdb_id": spec.get("pdb_id", ""),
        "ref": spec.get("ref", ""),
        "pocket_ligand": spec.get("pocket_ligand", ""),
        "pocket_residues": spec.get("pocket_residues", []),
        "chain": spec.get("chain", ""),
    }
    if spec.get("pdb_path"):
        path = Path(spec["pdb_path"])
        if not path.is_absolute():
            path = base / path
        side["ref"] = await storage.store(
            "pdb", path.read_bytes(), description=f"{spec['label']} receptor"
        )
    return side


class TestTheKnownSelectivePair:
    async def test_the_pipeline_calls_the_sign_of_every_control(
        self, controls_and_base, bound_context
    ):
        storage = bound_context
        controls, base = controls_and_base
        entries = controls["controls"]
        inputs = {
            "ligands": [entry["smiles"] for entry in entries],
            "target": await _as_side(controls["target"], storage, base),
            "counter": await _as_side(controls["counter"], storage, base),
        }

        state = {"inputs": inputs}
        state.update(await intake_node(state))
        assert not state.get("blocked"), state.get("blocked")

        state.update(await conformers_node(state))
        assert not state.get("blocked"), state.get("blocked")

        state.update(await paired_dock_node(state))
        assert not state.get("blocked"), state.get("blocked")

        state.update(await contacts_node(state))

        # Printed whatever happens: when a sign is wrong, the deltas and the
        # contacts are the whole diagnosis, and a bare assertion throws them
        # away.
        print("\n" + render_report(state))

        by_smiles = {
            row["smiles"]: row
            for row in state["paired_scores"]
            if row["status"] == "scored"
        }

        wrong, ties, missing = [], [], []
        for entry in entries:
            row = by_smiles.get(entry["smiles"])
            if row is None:
                missing.append(entry["name"])
                continue
            delta = row["delta"]
            if abs(delta) < NOISE_BAND_KCAL:
                ties.append(f"{entry['name']}: delta {delta:+.2f}")
                continue
            called = "target" if delta < 0 else "counter"
            if called != entry["expect"]:
                wrong.append(
                    f"{entry['name']}: delta {delta:+.2f} favours {called}, "
                    f"expected {entry['expect']}"
                )

        problems = []
        if missing:
            problems.append("not scored: " + ", ".join(missing))
        if wrong:
            problems.append("called backwards: " + "; ".join(wrong))
        if ties:
            problems.append(
                f"inside the {NOISE_BAND_KCAL} kcal/mol noise band, so not "
                "called at all: " + "; ".join(ties)
            )

        assert not problems, (
            "The pipeline does not reproduce known selectivity, so it cannot "
            "be trusted to find new. " + ". ".join(problems)
        )

    async def test_the_two_receptors_are_measured_as_one_pocket(
        self, controls_and_base, bound_context
    ):
        """If the boxes disagree the signs above mean nothing, so say which failed."""
        storage = bound_context
        controls, base = controls_and_base
        state = {
            "inputs": {
                "ligands": [controls["controls"][0]["smiles"]],
                "target": await _as_side(controls["target"], storage, base),
                "counter": await _as_side(controls["counter"], storage, base),
            }
        }

        state.update(await intake_node(state))

        assert not state.get("blocked"), state.get("blocked")
        correspondence = state["correspondence"]
        print("\n" + correspondence["summary"])
        assert correspondence["holds"]
        assert correspondence["discriminating"], (
            "The two pockets have no differing lining residue, so no pose can "
            "discriminate them and a delta cannot be attributed to selectivity."
        )
