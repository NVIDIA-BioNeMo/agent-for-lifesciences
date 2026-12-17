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

"""Tests for what dock_library refuses, and for taking a library by reference.

Both exist because of one run. A pocket centre taken from a different structure
put the box 60 A from the receptor; docking returned 0.00 for all 79 compounds
and the tool reported "Docked 79 of 79". The agent spent twelve iterations
misdiagnosing it as a coordinate-frame mismatch. Separately, the 100 compounds
the user asked for became 79 and then 62, because the SMILES were retyped from
a printout that had been truncated, and nothing downstream could tell a short
library from a small one.
"""

import csv
import io

import pytest

from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService
from api.tests.test_sdf_records import FakeIndexer
from api.tools.base import ContentType, _session_id_ctx, _storage_ctx
from api.tools.dock_library import (
    DockLibraryTool,
    LibraryError,
    box_occupancy,
    library_rows,
    pdb_heavy_atoms,
)

SESSION = "sess_dock"


def receptor_pdb(center=(0.0, 0.0, 0.0), atoms: int = 40) -> str:
    """A run of CA atoms along x from ``center``."""
    lines = []
    for i in range(atoms):
        x, y, z = center[0] + i * 1.5, center[1], center[2]
        lines.append(
            f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    return "\n".join(lines) + "\nEND\n"


def ligand_sdf(name: str = "cmp") -> str:
    """A two-atom molblock, enough for a span and an atom count."""
    return (
        f"{name}\n  fake\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\nM  END\n"
    )


def library_csv(rows: list[tuple[str, str, float]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["SMILES", "name", "count_PGK2"])
    for smiles, name, count in rows:
        writer.writerow([smiles, name, count])
    return buffer.getvalue().encode()


@pytest.fixture
def storage():
    service = DataStorageService(repository=InMemoryDataArtifactRepository())
    scoped = SessionScopedStorage(service, SESSION)
    storage_token = _storage_ctx.set(scoped)
    session_token = _session_id_ctx.set(SESSION)
    yield scoped
    _storage_ctx.reset(storage_token)
    _session_id_ctx.reset(session_token)


@pytest.fixture
def tool(monkeypatch):
    """A tool whose embedding and docking are stubbed; affinities are settable."""
    instance = DockLibraryTool()
    state = {"affinity": -8.5, "calls": []}

    async def embed(_self, smiles: str) -> str:
        return ligand_sdf()

    async def call_service(_self, *, endpoint, method, json_data, timeout):
        state["calls"].append(json_data)
        return {
            "success": True,
            "engine": "unidock",
            "results": [
                {
                    "name": entry["name"],
                    "best_affinity": state["affinity"],
                    "poses": [
                        {"rank": 1, "affinity": state["affinity"],
                         "sdf": ligand_sdf(entry["name"]), "pdbqt": "PDBQT"}
                    ],
                }
                for entry in json_data["ligands"]
            ],
        }

    monkeypatch.setattr(DockLibraryTool, "_embed", embed)
    monkeypatch.setattr(DockLibraryTool, "_call_service", call_service)
    instance._state = state
    return instance


# ------------------------------------------------------------------ geometry


def test_heavy_atoms_are_read_off_the_columns():
    points = pdb_heavy_atoms(
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\n"
        "ATOM      2  H   ALA A   1       9.000   9.000   9.000  1.00  0.00           H\n"
        "REMARK  nothing here\n"
    )

    assert points == [(1.0, 2.0, 3.0)], "hydrogens and non-atom records are skipped"


def test_occupancy_counts_what_the_box_holds_and_how_far_the_rest_is():
    points = [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (50.0, 0.0, 0.0)]

    inside = box_occupancy(points, (0.0, 0.0, 0.0), 20.0)
    assert inside["inside"] == 2 and inside["nearest_a"] == 0.0

    outside = box_occupancy(points, (100.0, 0.0, 0.0), 20.0)
    assert outside["inside"] == 0
    assert outside["nearest_a"] == 50.0
    assert outside["extent"]["x"] == (0.0, 50.0)


# -------------------------------------------------------------------- guards


@pytest.mark.asyncio
async def test_a_box_with_no_receptor_in_it_is_refused_before_docking(tool, storage):
    receptor = await storage.store("pdb", receptor_pdb().encode())

    result = await tool.execute({
        "receptor_pdb_ref": receptor, "smiles": ["CCO"],
        "center_x": -24.46, "center_y": -19.02, "center_z": -2.33,
    })

    assert result.content_type == ContentType.ERROR
    assert "contains no atom" in result.data
    assert "nearest receptor atom" in result.data
    assert "spans x" in result.data, "and where the receptor actually is"
    assert tool._state["calls"] == [], "refused before the run was paid for"


@pytest.mark.asyncio
async def test_a_box_over_the_receptor_is_docked(tool, storage):
    receptor = await storage.store("pdb", receptor_pdb().encode())

    result = await tool.execute({
        "receptor_pdb_ref": receptor, "smiles": ["CCO"],
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })

    assert result.content_type == ContentType.TEXT
    assert "Docked 1 of 1" in result.data


@pytest.mark.asyncio
async def test_a_run_that_scored_every_compound_at_zero_is_not_a_result(tool, storage):
    """What the box guard cannot catch: a box on the receptor that still
    scores nothing, which must not read as a table of weak binders."""
    receptor = await storage.store("pdb", receptor_pdb().encode())
    tool._state["affinity"] = 0.0

    result = await tool.execute({
        "receptor_pdb_ref": receptor, "smiles": ["CCO", "CCC"],
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })

    assert result.content_type == ContentType.ERROR
    assert "scored exactly 0.00" in result.data
    assert "no receptor" in result.data


@pytest.mark.asyncio
async def test_a_mostly_empty_box_is_reported_but_still_docked(tool, storage):
    """A shallow site is a caveat, not a refusal."""
    receptor = await storage.store("pdb", receptor_pdb(atoms=2).encode())

    result = await tool.execute({
        "receptor_pdb_ref": receptor, "smiles": ["CCO"],
        "center_x": 0.0, "center_y": 0.0, "center_z": 0.0, "box_size": 20.0,
    })

    assert result.content_type == ContentType.TEXT
    assert "most of it is solvent" in result.data


# ------------------------------------------------------------------- library


def test_a_library_is_read_by_its_own_column_names():
    rows = library_rows(library_csv([("CCO", "a", 5.0), ("CCC", "b", 9.0)]).decode())

    assert rows == [("a", "CCO"), ("b", "CCC")]


def test_a_library_can_be_ranked_and_cut():
    table = library_csv([("CCO", "a", 5.0), ("CCC", "b", 9.0), ("CCN", "c", 7.0)])

    assert library_rows(table.decode(), sort_by="count_PGK2", limit=2) == [
        ("b", "CCC"), ("c", "CCN"),
    ]
    assert library_rows(table.decode(), sort_by="count_PGK2", ascending=True)[0] == (
        "a", "CCO",
    )


def test_a_library_with_no_smiles_column_says_what_it_has():
    with pytest.raises(LibraryError, match="No SMILES column"):
        library_rows("alpha,beta\n1,2\n")
    with pytest.raises(LibraryError, match="no column 'nope'"):
        library_rows(library_csv([("CCO", "a", 1.0)]).decode(), smiles_column="nope")


def test_a_row_whose_sort_value_is_not_a_number_sorts_last():
    table = "SMILES,name,count\nCCO,a,\nCCC,b,9\n"

    assert library_rows(table, sort_by="count") == [("b", "CCC"), ("a", "CCO")]


@pytest.mark.asyncio
async def test_every_row_of_the_library_is_docked(tool, storage):
    """The failure this prevents: 100 compounds silently becoming 62."""
    receptor = await storage.store("pdb", receptor_pdb().encode())
    table = await storage.store(
        "csv", library_csv([(f"C{'C' * i}O", f"DEL_{i:04d}", float(100 - i))
                            for i in range(40)])
    )

    result = await tool.execute({
        "receptor_pdb_ref": receptor, "library_ref": table,
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })

    assert "Docked 40 of 40" in result.data
    assert len(tool._state["calls"][0]["ligands"]) == 40
    assert tool._state["calls"][0]["ligands"][0]["name"].startswith("DEL_")


@pytest.mark.asyncio
async def test_a_library_can_be_cut_to_the_top_rows(tool, storage):
    receptor = await storage.store("pdb", receptor_pdb().encode())
    table = await storage.store(
        "csv", library_csv([("CCO", "low", 1.0), ("CCC", "high", 99.0)])
    )

    result = await tool.execute({
        "receptor_pdb_ref": receptor, "library_ref": table,
        "sort_by": "count_PGK2", "max_compounds": 1,
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })

    assert "Docked 1 of 1" in result.data
    assert [l["name"] for l in tool._state["calls"][0]["ligands"]] == ["high"]


@pytest.mark.asyncio
async def test_two_ways_of_giving_the_library_at_once_is_refused(tool, storage):
    receptor = await storage.store("pdb", receptor_pdb().encode())
    table = await storage.store("csv", library_csv([("CCO", "a", 1.0)]))

    result = await tool.execute({
        "receptor_pdb_ref": receptor, "library_ref": table, "smiles": ["CCO"],
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })

    assert result.content_type == ContentType.ERROR
    assert "not several" in result.data


# ------------------------------------------------------------------- results


@pytest.mark.asyncio
async def test_the_ranking_names_the_pose_that_shows_each_compound(tool, storage):
    """So "show me the best one" is a copy, not a search through record numbers."""
    receptor = await storage.store("pdb", receptor_pdb().encode())

    result = await tool.execute({
        "receptor_pdb_ref": receptor, "smiles": ["CCO", "CCC"],
        "names": ["DEL_0000", "DEL_0001"],
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })

    poses_ref = result.metadata["poses_ref"]
    assert f"{poses_ref}:1" in result.data
    scores_ref = result.metadata["scores_ref"]
    assert scores_ref and scores_ref in result.data

    rows = list(csv.DictReader(io.StringIO((await storage.retrieve(scores_ref)).decode())))
    assert [r["compound"] for r in rows] == ["DEL_0000", "DEL_0001"]
    assert rows[0]["pose_ref"] == f"{poses_ref}:1"
    assert rows[0]["affinity_kcal_mol"] == "-8.50"
    assert rows[0]["smiles"] == "CCO"


@pytest.mark.asyncio
async def test_a_pose_reference_carries_its_compound_and_affinity(tool, storage):
    """The manifest the producing tool wrote reaches whoever resolves a record,
    so a pose can say which compound it is."""
    receptor = await storage.store("pdb", receptor_pdb().encode())

    result = await tool.execute({
        "receptor_pdb_ref": receptor, "smiles": ["CCO"], "names": ["DEL_0058"],
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })

    poses_ref = result.metadata["poses_ref"]
    # Records are indexed by the rdkit service, which no unit test has.
    await storage.attach_record_index(
        poses_ref, await FakeIndexer()(await storage.retrieve(poses_ref))
    )
    _, metadata = await storage.retrieve_with_metadata(f"{poses_ref}:1")

    assert metadata["compound"] == "DEL_0058"
    assert metadata["affinity_kcal_mol"] == -8.5
    assert metadata["rank"] == 1
    assert metadata["receptor_ref"] == receptor, "inherited from the whole file"


# --------------------------------------------------------- batching & length


def test_library_rows_supports_offset_pagination_after_sorting():
    table = library_csv(
        [("CCO", "c1", 10.0), ("CCC", "c2", 40.0), ("CCN", "c3", 30.0), ("CCCl", "c4", 20.0)]
    ).decode()

    batch1 = library_rows(table, sort_by="count_PGK2", offset=0, limit=2)
    batch2 = library_rows(table, sort_by="count_PGK2", offset=2, limit=2)
    assert batch1 == [("c2", "CCC"), ("c3", "CCN")]
    assert batch2 == [("c4", "CCCl"), ("c1", "CCO")]

    with pytest.raises(LibraryError, match="offset must be >= 0"):
        library_rows(table, offset=-1)
    with pytest.raises(LibraryError, match="past the end"):
        library_rows(table, offset=4)


@pytest.mark.asyncio
async def test_library_ref_offset_batches_and_preserves_unique_default_names(tool, storage):
    """Nameless CSV paginated with offset gets cmp0003/cmp0004 instead of colliding cmp0001."""
    receptor = await storage.store("pdb", receptor_pdb().encode())
    csv_no_names = "SMILES,count_PGK2\nCCO,10\nCCC,40\nCCN,30\nCCCl,20\n".encode()
    table = await storage.store("csv", csv_no_names)

    result = await tool.execute({
        "receptor_pdb_ref": receptor,
        "library_ref": table,
        "sort_by": "count_PGK2",
        "offset": 2,
        "max_compounds": 2,
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })

    assert result.content_type == ContentType.TEXT
    assert "Docked 2 of 2" in result.data
    docked_names = [l["name"] for l in tool._state["calls"][0]["ligands"]]
    assert docked_names == ["cmp0003", "cmp0004"]


@pytest.mark.asyncio
async def test_large_library_docks_in_chunks_without_150_cap(tool, storage):
    """Libraries >150 compounds are no longer refused; sync fallback chunks cleanly."""
    receptor = await storage.store("pdb", receptor_pdb().encode())
    big_csv = library_csv([(f"C{'C' * (i % 5)}O", f"c{i}", float(i)) for i in range(160)])
    table = await storage.store("csv", big_csv)

    result = await tool.execute({
        "receptor_pdb_ref": receptor,
        "library_ref": table,
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })

    assert result.content_type == ContentType.TEXT
    assert "Docked 160 of 160" in result.data
    # 160 compounds split into chunks of 64 (64 + 64 + 32 = 3 calls).
    assert [len(c["ligands"]) for c in tool._state["calls"]] == [64, 64, 32]


@pytest.mark.asyncio
async def test_duplicate_names_column_is_refused_upfront(tool, storage):
    """Passing a non-unique column like count_PGK2 as names_column is rejected immediately."""
    receptor = await storage.store("pdb", receptor_pdb().encode())
    csv_dup_counts = "SMILES,count_PGK2\nCCO,5\nCCC,5\nCCN,1\n".encode()
    table = await storage.store("csv", csv_dup_counts)

    result = await tool.execute({
        "receptor_pdb_ref": receptor,
        "library_ref": table,
        "names_column": "count_PGK2",
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })

    assert result.content_type == ContentType.ERROR
    assert result.metadata.get("invalid_arguments") is True
    assert "Duplicate compound names" in result.data
    assert "count_PGK2" in result.data
    assert tool._state["calls"] == []


@pytest.mark.asyncio
async def test_mismatched_names_and_smiles_lengths_are_refused(tool, storage):
    """Prevents silently docking truncated/fabricated inline SMILES lists (150 names vs 99 SMILES)."""
    receptor = await storage.store("pdb", receptor_pdb().encode())

    result = await tool.execute({
        "receptor_pdb_ref": receptor,
        "smiles": ["CCO", "CCC"],
        "names": ["batch2_cmp001", "batch2_cmp002", "batch2_cmp003"],
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })

    assert result.content_type == ContentType.ERROR
    assert "Length mismatch" in result.data
    assert "got 3 names for 2 smiles" in result.data
    assert tool._state["calls"] == [], "refused before embedding or docking"


# --------------------------------------------------- conformer deduplication


@pytest.mark.asyncio
async def test_parallel_and_sequential_dock_library_calls_embed_each_smiles_once(
    tool, storage, monkeypatch
):
    """7 parallel receptors on the same library share one in-flight embed per SMILES."""
    import asyncio

    receptors = [
        await storage.store("pdb", receptor_pdb().encode()) for _ in range(7)
    ]
    table = await storage.store(
        "csv",
        library_csv([
            ("CCO", "c1", 10.0),
            ("CCC", "c2", 20.0),
            ("CCN", "c3", 30.0),
        ]),
    )

    embed_calls: list[str] = []

    async def counting_embed(_self, smiles: str) -> str:
        embed_calls.append(smiles)
        await asyncio.sleep(0.02)
        return ligand_sdf(f"conf_{smiles}_{len(embed_calls)}")

    monkeypatch.setattr(DockLibraryTool, "_embed", counting_embed)

    results = await asyncio.gather(*(
        tool.execute({
            "receptor_pdb_ref": rec,
            "library_ref": table,
            "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
        })
        for rec in receptors
    ))

    assert all(r.content_type == ContentType.TEXT for r in results)
    assert sorted(embed_calls) == ["CCC", "CCN", "CCO"]
    # Every receptor received the exact same conformer for every compound.
    sdfs_per_call = [
        {lig["name"]: lig["sdf"] for lig in call["ligands"]}
        for call in tool._state["calls"]
    ]
    assert all(m == sdfs_per_call[0] for m in sdfs_per_call)

    # A subsequent sequential call against an 8th receptor hits the cache (0 new embeds).
    rec8 = await storage.store("pdb", receptor_pdb().encode())
    res8 = await tool.execute({
        "receptor_pdb_ref": rec8,
        "library_ref": table,
        "center_x": 10.0, "center_y": 0.0, "center_z": 0.0,
    })
    assert res8.content_type == ContentType.TEXT
    assert len(embed_calls) == 3


@pytest.mark.asyncio
async def test_conformer_dedup_handles_partial_and_full_cancellation_and_errors(
    tool, monkeypatch
):
    import asyncio

    started = asyncio.Event()
    release = asyncio.Event()
    underlying_cancelled = False

    async def slow_embed(_self, smiles: str) -> str:
        nonlocal underlying_cancelled
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            underlying_cancelled = True
            raise
        return ligand_sdf(smiles)

    monkeypatch.setattr(DockLibraryTool, "_embed", slow_embed)

    # Partial cancellation: cancelling waiter 1 must NOT abort waiter 2.
    w1 = asyncio.create_task(tool._embed_cached("CCO"))
    w2 = asyncio.create_task(tool._embed_cached("CCO"))
    await started.wait()
    w1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w1
    assert not underlying_cancelled
    release.set()
    assert await w2 == ligand_sdf("CCO")

    # Full cancellation: cancelling the sole waiter cancels the underlying embed.
    started.clear()
    release.clear()
    underlying_cancelled = False
    sole = asyncio.create_task(tool._embed_cached("CCC"))
    await started.wait()
    sole.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sole
    await asyncio.sleep(0)
    assert underlying_cancelled is True
    assert tool._inflight_embeds == {}

    # Transient errors are not cached so a subsequent call can succeed.
    attempts = 0

    async def flaky_embed(_self, smiles: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ValueError("transient rdkit error")
        return ligand_sdf(smiles)

    monkeypatch.setattr(DockLibraryTool, "_embed", flaky_embed)
    with pytest.raises(ValueError, match="transient rdkit error"):
        await tool._embed_cached("CCN")
    assert await tool._embed_cached("CCN") == ligand_sdf("CCN")
    assert attempts == 2

