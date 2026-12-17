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

"""Offline unit tests for fetch_and_clean_pdb multi-MODEL, chain, and mmCIF handling."""

from __future__ import annotations

import asyncio
import gzip
import io

import pytest
from Bio.PDB import PDBParser

from api.tools import rcsb
from api.tools.base import ContentType


# ---------------------------------------------------------------------------
# Synthetic PDB / mmCIF builders
# ---------------------------------------------------------------------------


def _pdb_atom(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float],
    *,
    record: str = "ATOM",
    altloc: str = " ",
    icode: str = " ",
    occ: float = 1.0,
    element: str | None = None,
) -> str:
    el = element or name.strip()[0]
    atom_field = f" {name:<3}" if len(name) < 4 else f"{name:<4}"
    return (
        f"{record:<6}{serial:5d} {atom_field}{altloc}{resname:>3} {chain}"
        f"{resseq:4d}{icode}   "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occ:6.2f} 20.00          {el:>2}"
    )


def _protein_and_ligand_lines(
    chain: str,
    *,
    y_sign: float = 1.0,
    lig_name: str = "2GJ",
    lig_resseq: int = 1225,
    lig_xyz: tuple[float, float, float] | None = None,
    with_water: bool = True,
    with_altloc: bool = False,
    start_serial: int = 1,
) -> list[str]:
    serial = start_serial
    lines: list[str] = []
    # Two protein residues (ALA 1, ASP 93)
    for resseq, resname, base_x in ((1, "ALA", 10.0), (93, "ASP", 24.0)):
        for atom_name, dx, dy, dz, el in (
            ("N", -0.5, 0.0, 0.0, "N"),
            ("CA", 0.0, 0.0, 0.0, "C"),
            ("C", 0.5, 0.0, 0.0, "C"),
            ("O", 0.5, 0.5, 0.0, "O"),
        ):
            xyz = (base_x + dx, y_sign * (12.0 + dy), 24.5 + dz)
            if with_altloc and resseq == 93 and atom_name == "CA":
                lines.append(
                    _pdb_atom(serial, atom_name, resname, chain, resseq, xyz, altloc="A", occ=0.7, element=el)
                )
                serial += 1
                lines.append(
                    _pdb_atom(
                        serial,
                        atom_name,
                        resname,
                        chain,
                        resseq,
                        (xyz[0] + 0.3, xyz[1], xyz[2]),
                        altloc="B",
                        occ=0.3,
                        element=el,
                    )
                )
                serial += 1
            else:
                lines.append(_pdb_atom(serial, atom_name, resname, chain, resseq, xyz, element=el))
                serial += 1

    # Drug-like ligand (2 heavy atoms centered at lig_xyz)
    lx, ly, lz = lig_xyz if lig_xyz is not None else (32.5, y_sign * 8.33, 24.93)
    lines.append(
        _pdb_atom(serial, "C1", lig_name, chain, lig_resseq, (lx - 0.5, ly, lz), record="HETATM", element="C")
    )
    serial += 1
    lines.append(
        _pdb_atom(serial, "O1", lig_name, chain, lig_resseq, (lx + 0.5, ly, lz), record="HETATM", element="O")
    )
    serial += 1

    # Buffer additive (always removed)
    lines.append(
        _pdb_atom(serial, "S", "SO4", chain, 1500, (lx + 5.0, ly, lz), record="HETATM", element="S")
    )
    serial += 1

    if with_water:
        lines.append(
            _pdb_atom(serial, "O", "HOH", chain, 2001, (lx, ly + 2.0, lz), record="HETATM", element="O")
        )
        serial += 1

    return lines


def _multi_model_biomt_dimer_pdb(*, with_altloc: bool = False, expdta: str = "X-RAY DIFFRACTION") -> str:
    """2VCI-like crystallographic homodimer: MODEL 1 chain A (+8.33) & MODEL 2 chain A (-8.33)."""
    lines = [f"EXPDTA    {expdta}"]
    lines.append("MODEL        1")
    lines.extend(
        _protein_and_ligand_lines(
            "A", y_sign=1.0, lig_xyz=(32.50, 8.33, 24.93), with_altloc=with_altloc
        )
    )
    lines.append("ENDMDL")
    lines.append("MODEL        2")
    lines.extend(
        _protein_and_ligand_lines(
            "A", y_sign=-1.0, lig_xyz=(32.64, -8.33, 24.93), with_altloc=with_altloc
        )
    )
    lines.append("ENDMDL")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _mpro_like_two_chain_biomt_pdb() -> str:
    """6LU7-like dimer: MODEL 1 has chains A, C; MODEL 2 has chains A, C."""
    lines = ["EXPDTA    X-RAY DIFFRACTION"]
    for model_num, y_sign in ((1, 1.0), (2, -1.0)):
        lines.append(f"MODEL        {model_num}")
        lines.extend(_protein_and_ligand_lines("A", y_sign=y_sign, lig_xyz=(10.0, y_sign * 5.0, 20.0)))
        lines.append(
            _pdb_atom(100, "CA", "GLY", "C", 1, (15.0, y_sign * 5.0, 20.0), element="C")
        )
        lines.append("ENDMDL")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _nmr_ensemble_pdb(num_models: int = 3) -> str:
    """1D3Z-like Solution NMR ensemble with multiple conformer MODELs."""
    lines = ["EXPDTA    SOLUTION NMR", f"NUMMDL    {num_models}"]
    for m in range(1, num_models + 1):
        lines.append(f"MODEL        {m}")
        lines.extend(
            _protein_and_ligand_lines(
                "A", y_sign=1.0, lig_xyz=(1.0 * m, 2.0 * m, 3.0 * m), with_water=False
            )
        )
        lines.append("ENDMDL")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _minimal_mmcif(
    chains_spec: list[tuple[str, float]],
    *,
    method: str = "X-RAY DIFFRACTION",
    loop_exptl: bool = False,
    num_models: int = 1,
) -> str:
    """Build a valid mmCIF file with arbitrary (including multi-char) auth_asym_id chains."""
    lines = ["data_TEST"]
    if loop_exptl:
        lines.extend(["loop_", "_exptl.entry_id", "_exptl.method", f"TEST '{method}'"])
    else:
        lines.append(f'_exptl.method "{method}"')

    lines.extend(
        [
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_entity_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_atom_id",
            "_atom_site.pdbx_PDB_model_num",
        ]
    )
    serial = 1
    for model_num in range(1, num_models + 1):
        for chain_id, y_val in chains_spec:
            lines.append(
                f"ATOM {serial} C CA . ALA {chain_id} 1 1 ? 10.000 {y_val:7.3f} 20.000 "
                f"1.00 20.00 1 ALA {chain_id} CA {model_num}"
            )
            serial += 1
            lines.append(
                f"HETATM {serial} C C1 . 2GJ {chain_id} 2 . ? 32.500 {y_val:7.3f} 24.930 "
                f"1.00 20.00 1225 2GJ {chain_id} C1 {model_num}"
            )
            serial += 1
            lines.append(
                f"HETATM {serial} O O . HOH {chain_id} 3 . ? 30.000 {y_val:7.3f} 24.930 "
                f"1.00 20.00 2001 HOH {chain_id} O {model_num}"
            )
            serial += 1
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Fixtures & HTTP stub helper
# ---------------------------------------------------------------------------


@pytest.fixture
def storage():
    from api.storage import DataStorageService, InMemoryDataArtifactRepository
    from api.storage.scoped import SessionScopedStorage
    from api.tools.base import _storage_ctx

    store = SessionScopedStorage(
        DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=None), "s"
    )
    token = _storage_ctx.set(store)
    yield store
    _storage_ctx.reset(token)


def _mock_rcsb(
    monkeypatch,
    url_payloads: dict[str, tuple[int, str]],
    *,
    title: str = "Synthetic Test Structure",
    resolution: float | None = 2.0,
) -> list[str]:
    """Patch httpx.AsyncClient and _get_entry_facts; return the list of requested URLs."""
    requested_urls: list[str] = []

    class FakeResponse:
        def __init__(self, status_code: int, text: str):
            self.status_code = status_code
            self.content = gzip.compress(text.encode("utf-8")) if status_code == 200 else b""

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url: str):
            requested_urls.append(url)
            if url in url_payloads:
                status, body = url_payloads[url]
                return FakeResponse(status, body)
            return FakeResponse(404, "")

    async def fake_facts(self, pdb_id: str):
        return title, resolution

    monkeypatch.setattr(rcsb.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(rcsb.FetchAndCleanPdbTool, "_get_entry_facts", fake_facts)
    return requested_urls


# ---------------------------------------------------------------------------
# Tests: BIOMT flattening (default assembly_mode="complete")
# ---------------------------------------------------------------------------


def test_complete_mode_flattens_biomt_homodimer_and_preserves_model1_binding_site(
    storage, monkeypatch
):
    """2VCI-like 2-MODEL dimer flattens to chains A, B with MODEL 1 site primary."""
    pdb_text = _multi_model_biomt_dimer_pdb(with_altloc=True)
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/2VCI.pdb1.gz": (200, pdb_text)},
        title="HSP90 alpha NTD with luminespib",
        resolution=2.0,
    )

    tool = rcsb.FetchAndCleanPdbTool()
    result = asyncio.run(tool.execute({"pdb_id": "2VCI", "keep_ligands": False}))

    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    meta = result.metadata
    assert meta["assembly_mode"] == "complete"
    assert meta["source_format"] == "pdb"
    assert meta["models_in_source"] == 2
    assert meta["models_kept"] == 2
    assert meta["was_flattened"] is True
    assert meta["is_nmr_ensemble"] is False
    assert meta["chains"] == ["A", "B"]
    assert meta["chain_remapping"] == [{"chain": "B", "source_model": 2, "source_chain": "A"}]
    assert meta["water_molecules_removed"] == 2
    # 8 protein atoms per chain (altloc B stripped in BOTH models) = 16 protein atoms
    assert meta["atoms_after_cleaning"] == 16

    # Both binding sites preserved with unique keys; MODEL 1 (chain A, y=+8.33) is FIRST
    sites = meta["ligand_binding_sites"]
    assert list(sites.keys()) == ["2GJ_A_1225", "2GJ_B_1225"]
    assert sites["2GJ_A_1225"]["center_y"] == pytest.approx(8.33)
    assert sites["2GJ_B_1225"]["center_y"] == pytest.approx(-8.33)

    # Stored PDB is strictly single-MODEL (no MODEL/ENDMDL) with REMARK 2 and both chains
    stored = asyncio.run(storage.retrieve(result.data)).decode("utf-8")
    assert "MODEL " not in stored
    assert "ENDMDL" not in stored
    assert stored.startswith("REMARK   2 RESOLUTION.    2.00 ANGSTROMS.\n")
    parsed = PDBParser(QUIET=True).get_structure("check", io.StringIO(stored))
    assert len(list(parsed.get_models())) == 1
    assert [c.id for c in parsed[0]] == ["A", "B"]

    # Agent response text reports flattening, remapping, monomer tip, and primary chain A site
    msg = meta["message"]
    assert "2 crystallographic symmetry copies flattened into 1 model" in msg
    assert "MODEL 2 chain A -> chain B" in msg
    assert "assembly_mode='first_model'" in msg
    assert "center_y=8.33" in msg
    assert "RECOMMENDED:** For vina_dock, use the 2GJ (chain A) binding site" in msg


def test_complete_mode_flattens_two_chain_mpro_like_biomt_dimer(storage, monkeypatch):
    """6LU7-like dimer (MODEL 1: A, C; MODEL 2: A, C) remaps deterministically to A, C, B, D."""
    pdb_text = _mpro_like_two_chain_biomt_pdb()
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/6LU7.pdb1.gz": (200, pdb_text)},
        resolution=2.16,
    )

    result = asyncio.run(rcsb.FetchAndCleanPdbTool().execute({"pdb_id": "6LU7"}))
    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    assert result.metadata["chains"] == ["A", "C", "B", "D"]
    assert result.metadata["chain_remapping"] == [
        {"chain": "B", "source_model": 2, "source_chain": "A"},
        {"chain": "D", "source_model": 2, "source_chain": "C"},
    ]

    stored = asyncio.run(storage.retrieve(result.data)).decode("utf-8")
    assert "MODEL " not in stored
    parsed = PDBParser(QUIET=True).get_structure("check", io.StringIO(stored))
    assert [c.id for c in parsed[0]] == ["A", "C", "B", "D"]


# ---------------------------------------------------------------------------
# Tests: assembly_mode="first_model" and "asymmetric_unit"
# ---------------------------------------------------------------------------


def test_first_model_mode_keeps_only_model1_and_reports_omitted_copies(storage, monkeypatch):
    """assembly_mode='first_model' keeps MODEL 1 only and documents omitted copies."""
    pdb_text = _multi_model_biomt_dimer_pdb()
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/2VCI.pdb1.gz": (200, pdb_text)},
    )

    result = asyncio.run(
        rcsb.FetchAndCleanPdbTool().execute(
            {"pdb_id": "2VCI", "assembly_mode": "first_model"}
        )
    )
    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    meta = result.metadata
    assert meta["assembly_mode"] == "first_model"
    assert meta["models_in_source"] == 2
    assert meta["models_kept"] == 1
    assert meta["was_flattened"] is False
    assert meta["chains"] == ["A"]
    assert meta["chain_remapping"] == []
    assert meta["atoms_after_cleaning"] == 8
    assert list(meta["ligand_binding_sites"].keys()) == ["2GJ_A_1225"]
    assert meta["ligand_binding_sites"]["2GJ_A_1225"]["center_y"] == pytest.approx(8.33)
    assert "kept MODEL 1 of 2 (omitted 1 symmetry copy" in meta["message"]


def test_first_model_keeps_all_chains_of_non_crystallographic_dimer(storage, monkeypatch):
    """1HSG-like single-MODEL dimer (chains A, B) stays intact under first_model."""
    lines = ["EXPDTA    X-RAY DIFFRACTION"]
    lines.extend(_protein_and_ligand_lines("A", y_sign=1.0, start_serial=1))
    lines.extend(_protein_and_ligand_lines("B", y_sign=-1.0, start_serial=50))
    lines.append("END")
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/1HSG.pdb1.gz": (200, "\n".join(lines) + "\n")},
    )

    result = asyncio.run(
        rcsb.FetchAndCleanPdbTool().execute(
            {"pdb_id": "1HSG", "assembly_mode": "first_model"}
        )
    )
    assert result.content_type == ContentType.DATA_REFERENCE
    assert result.metadata["chains"] == ["A", "B"]
    assert result.metadata["models_in_source"] == 1


def test_asymmetric_unit_fetches_deposited_url_and_guards_nmr_models(storage, monkeypatch):
    """assembly_mode='asymmetric_unit' hits {pdb_id}.pdb.gz and keeps MODEL 1 for NMR."""
    nmr_pdb = _nmr_ensemble_pdb(num_models=4)
    urls = _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/1D3Z.pdb.gz": (200, nmr_pdb)},
        resolution=None,
    )

    result = asyncio.run(
        rcsb.FetchAndCleanPdbTool().execute(
            {"pdb_id": "1D3Z", "assembly_mode": "asymmetric_unit"}
        )
    )
    assert urls == ["https://files.rcsb.org/download/1D3Z.pdb.gz"]
    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    meta = result.metadata
    assert meta["assembly_mode"] == "asymmetric_unit"
    assert meta["assembly_id"] is None
    assert meta["models_in_source"] == 4
    assert meta["models_kept"] == 1
    assert meta["was_flattened"] is False
    assert meta["is_nmr_ensemble"] is True
    assert meta["chains"] == ["A"]
    assert "Source: asymmetric unit (deposited coordinates)" in meta["message"]
    assert "NMR ensemble: kept representative MODEL 1 of 4 conformers" in meta["message"]


# ---------------------------------------------------------------------------
# Tests: NMR guard under complete mode (PDB & mmCIF)
# ---------------------------------------------------------------------------


def test_nmr_guard_never_flattens_conformers_in_complete_mode_pdb(storage, monkeypatch):
    """EXPDTA SOLUTION NMR with multiple MODELs keeps MODEL 1 only under complete mode."""
    nmr_pdb = _nmr_ensemble_pdb(num_models=3)
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/2NMR.pdb1.gz": (200, nmr_pdb)},
        resolution=None,
    )

    result = asyncio.run(
        rcsb.FetchAndCleanPdbTool().execute({"pdb_id": "2NMR", "assembly_mode": "complete"})
    )
    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    meta = result.metadata
    assert meta["is_nmr_ensemble"] is True
    assert meta["was_flattened"] is False
    assert meta["models_in_source"] == 3
    assert meta["models_kept"] == 1
    assert meta["chains"] == ["A"]
    assert meta["atoms_after_cleaning"] == 8
    assert "conformational states are never merged into chains" in meta["message"]


def test_nmr_guard_works_for_mmcif_loop_exptl_method(storage, monkeypatch):
    """mmCIF fallback with loop_ _exptl.method 'SOLUTION NMR' never flattens conformers."""
    cif_text = _minimal_mmcif([("A", 5.0)], method="SOLUTION NMR", loop_exptl=True, num_models=3)
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/3NMR-assembly1.cif.gz": (200, cif_text)},
        resolution=None,
    )

    result = asyncio.run(
        rcsb.FetchAndCleanPdbTool().execute({"pdb_id": "3NMR", "assembly_mode": "complete"})
    )
    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    meta = result.metadata
    assert meta["source_format"] == "mmcif"
    assert meta["is_nmr_ensemble"] is True
    assert meta["was_flattened"] is False
    assert meta["models_in_source"] == 3
    assert meta["models_kept"] == 1
    assert meta["chains"] == ["A"]


# ---------------------------------------------------------------------------
# Tests: chains filter
# ---------------------------------------------------------------------------


def test_chains_filter_selects_specific_post_flattening_chain(storage, monkeypatch):
    """chains=['A'] keeps MODEL 1 only; chains=['B'] keeps MODEL 2 remapped to B."""
    pdb_text = _multi_model_biomt_dimer_pdb()
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/2VCI.pdb1.gz": (200, pdb_text)},
    )
    tool = rcsb.FetchAndCleanPdbTool()

    res_a = asyncio.run(tool.execute({"pdb_id": "2VCI", "chains": ["A"]}))
    assert res_a.content_type == ContentType.DATA_REFERENCE, res_a.data
    assert res_a.metadata["chains"] == ["A"]
    assert res_a.metadata["chain_remapping"] == []
    assert list(res_a.metadata["ligand_binding_sites"].keys()) == ["2GJ_A_1225"]
    assert res_a.metadata["ligand_binding_sites"]["2GJ_A_1225"]["center_y"] == pytest.approx(8.33)
    assert "Chain filter: kept A (from available A, B)" in res_a.metadata["message"]

    res_b = asyncio.run(tool.execute({"pdb_id": "2VCI", "chains": ["B"]}))
    assert res_b.content_type == ContentType.DATA_REFERENCE, res_b.data
    assert res_b.metadata["chains"] == ["B"]
    assert res_b.metadata["chain_remapping"] == [
        {"chain": "B", "source_model": 2, "source_chain": "A"}
    ]
    assert list(res_b.metadata["ligand_binding_sites"].keys()) == ["2GJ_B_1225"]
    assert res_b.metadata["ligand_binding_sites"]["2GJ_B_1225"]["center_y"] == pytest.approx(-8.33)


def test_chains_filter_is_case_sensitive_and_errors_clearly_on_missing(storage, monkeypatch):
    """Case-sensitive chain IDs ('A' vs 'a') stay distinct; missing chains return actionable error."""
    lines = ["EXPDTA    X-RAY DIFFRACTION"]
    lines.extend(_protein_and_ligand_lines("A", y_sign=1.0, start_serial=1))
    lines.extend(_protein_and_ligand_lines("a", y_sign=-1.0, start_serial=50))
    lines.append("END")
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/9CAS.pdb1.gz": (200, "\n".join(lines) + "\n")},
    )
    tool = rcsb.FetchAndCleanPdbTool()

    res_lower = asyncio.run(tool.execute({"pdb_id": "9CAS", "chains": ["a"]}))
    assert res_lower.content_type == ContentType.DATA_REFERENCE, res_lower.data
    assert res_lower.metadata["chains"] == ["a"]
    assert res_lower.metadata["ligand_binding_sites"]["2GJ_a_1225"]["center_y"] == pytest.approx(-8.33)

    res_missing = asyncio.run(tool.execute({"pdb_id": "9CAS", "chains": ["Z"]}))
    assert res_missing.content_type == ContentType.ERROR
    assert "Z" in res_missing.data
    assert "Available chains: A, a" in res_missing.data


# ---------------------------------------------------------------------------
# Tests: mmCIF 404 fallback & multi-char auth_asym_id remapping
# ---------------------------------------------------------------------------


def test_mmcif_fallback_parses_and_remaps_multichar_chain_ids(storage, monkeypatch):
    """404 on .pdb1.gz falls back to -assembly1.cif.gz and remaps 'A-2' -> 'B'."""
    cif_text = _minimal_mmcif([("A", 8.33), ("A-2", -8.33)])
    urls = _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/2VCI-assembly1.cif.gz": (200, cif_text)},
        resolution=2.0,
    )

    tool = rcsb.FetchAndCleanPdbTool()
    result = asyncio.run(tool.execute({"pdb_id": "2VCI"}))
    assert urls == [
        "https://files.rcsb.org/download/2VCI.pdb1.gz",
        "https://files.rcsb.org/download/2VCI-assembly1.cif.gz",
    ]
    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    meta = result.metadata
    assert meta["source_format"] == "mmcif"
    assert meta["chains"] == ["A", "B"]
    assert meta["chain_remapping"] == [{"chain": "B", "source_model": 1, "source_chain": "A-2"}]
    assert list(meta["ligand_binding_sites"].keys()) == ["2GJ_A_1225", "2GJ_B_1225"]
    assert "Source format: mmCIF (converted to PDB)" in meta["message"]
    assert "chain A-2 -> chain B" in meta["message"]

    # Selecting by original mmCIF multi-char ID 'A-2' also works
    res_orig = asyncio.run(tool.execute({"pdb_id": "2VCI", "chains": ["A-2"]}))
    assert res_orig.content_type == ContentType.DATA_REFERENCE, res_orig.data
    assert res_orig.metadata["chains"] == ["B"]
    assert res_orig.metadata["ligand_binding_sites"]["2GJ_B_1225"]["center_y"] == pytest.approx(-8.33)


def test_two_pass_chain_assignment_never_steals_native_single_char_id(storage, monkeypatch):
    """Multi-char 'AA' listed before native 'A' and 'B' gets 'C', preserving 'A' and 'B'."""
    cif_text = _minimal_mmcif([("AA", 1.0), ("A", 2.0), ("B", 3.0)])
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/8TWO-assembly1.cif.gz": (200, cif_text)},
    )

    result = asyncio.run(rcsb.FetchAndCleanPdbTool().execute({"pdb_id": "8TWO"}))
    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    assert result.metadata["chains"] == ["C", "A", "B"]
    assert result.metadata["chain_remapping"] == [
        {"chain": "C", "source_model": 1, "source_chain": "AA"}
    ]


# ---------------------------------------------------------------------------
# Tests: Legacy PDB format limit guards (>62 chains, resseq >9999, >99,999 atoms)
# ---------------------------------------------------------------------------


def test_over_62_chains_errors_with_guidance_and_succeeds_with_chains_subset(storage, monkeypatch):
    """7K00-like >62-chain mmCIF returns actionable error, but chains=[...] succeeds."""
    specs = [(f"C{i:02d}", float(i)) for i in range(65)]
    cif_text = _minimal_mmcif(specs, method="ELECTRON MICROSCOPY")
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/7K00-assembly1.cif.gz": (200, cif_text)},
        resolution=2.4,
    )
    tool = rcsb.FetchAndCleanPdbTool()

    err = asyncio.run(tool.execute({"pdb_id": "7K00"}))
    assert err.content_type == ContentType.ERROR
    assert "65 chains" in err.data
    assert "62" in err.data
    assert "chains=[...]" in err.data

    subset = asyncio.run(tool.execute({"pdb_id": "7K00", "chains": ["C00", "C64"]}))
    assert subset.content_type == ContentType.DATA_REFERENCE, subset.data
    assert subset.metadata["chains"] == ["A", "B"]
    assert subset.metadata["chain_remapping"] == [
        {"chain": "A", "source_model": 1, "source_chain": "C00"},
        {"chain": "B", "source_model": 1, "source_chain": "C64"},
    ]


def test_resseq_overflow_returns_actionable_error_instead_of_traceback(storage, monkeypatch):
    """Residue number > 9999 in mmCIF raises PDBIOException -> clean actionable error."""
    cif_text = "\n".join(
        [
            "data_BIGRES",
            '_exptl.method "X-RAY DIFFRACTION"',
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_entity_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_atom_id",
            "_atom_site.pdbx_PDB_model_num",
            "ATOM 1 C CA . ALA A 1 1 ? 1.000 2.000 3.000 1.00 20.00 10001 ALA A CA 1",
        ]
    ) + "\n"
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/9BIG-assembly1.cif.gz": (200, cif_text)},
    )

    result = asyncio.run(rcsb.FetchAndCleanPdbTool().execute({"pdb_id": "9BIG"}))
    assert result.content_type == ContentType.ERROR
    assert "exceeds legacy PDB format limits" in result.data
    assert "chains=[...]" in result.data


def test_atom_count_overflow_guard_returns_actionable_error(storage, monkeypatch):
    """Structures exceeding _MAX_PDB_ATOMS return a clean error advising subsetting."""
    pdb_text = _multi_model_biomt_dimer_pdb()
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/2VCI.pdb1.gz": (200, pdb_text)},
    )
    monkeypatch.setattr(rcsb, "_MAX_PDB_ATOMS", 10)

    result = asyncio.run(rcsb.FetchAndCleanPdbTool().execute({"pdb_id": "2VCI"}))
    assert result.content_type == ContentType.ERROR
    assert "exceeding the 10-atom limit" in result.data
    assert "assembly_mode='first_model'" in result.data


# ---------------------------------------------------------------------------
# Tests: Insertion codes, input validation, and schema contract
# ---------------------------------------------------------------------------


def test_ligand_insertion_codes_do_not_collide_in_binding_sites(storage, monkeypatch):
    """Ligands sharing resseq with distinct insertion codes get distinct binding-site keys."""
    lines = [
        "EXPDTA    X-RAY DIFFRACTION",
        _pdb_atom(1, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0), element="C"),
        _pdb_atom(2, "C1", "LIG", "A", 500, (5.0, 0.0, 0.0), record="HETATM", icode="A", element="C"),
        _pdb_atom(3, "C1", "LIG", "A", 500, (15.0, 0.0, 0.0), record="HETATM", icode="B", element="C"),
        "END",
    ]
    _mock_rcsb(
        monkeypatch,
        {"https://files.rcsb.org/download/9INS.pdb1.gz": (200, "\n".join(lines) + "\n")},
    )

    result = asyncio.run(rcsb.FetchAndCleanPdbTool().execute({"pdb_id": "9INS"}))
    assert result.content_type == ContentType.DATA_REFERENCE, result.data
    sites = result.metadata["ligand_binding_sites"]
    assert list(sites.keys()) == ["LIG_A_500A", "LIG_A_500B"]
    assert sites["LIG_A_500A"]["center_x"] == pytest.approx(5.0)
    assert sites["LIG_A_500B"]["center_x"] == pytest.approx(15.0)


@pytest.mark.parametrize(
    "bad_args",
    [
        {"pdb_id": "2VCI", "assembly_mode": "bogus"},
        {"pdb_id": "2VCI", "assembly_id": 0},
        {"pdb_id": "2VCI", "assembly_id": True},
        {"pdb_id": "2VCI", "chains": []},
        {"pdb_id": "2VCI", "chains": "A"},
        {"pdb_id": "2VCI", "chains": [""]},
    ],
)
def test_invalid_arguments_return_error(storage, bad_args):
    result = asyncio.run(rcsb.FetchAndCleanPdbTool().execute(bad_args))
    assert result.content_type == ContentType.ERROR


def test_schema_documents_assembly_mode_and_chains():
    schema = rcsb.FetchAndCleanPdbTool().get_schema()["function"]
    desc = schema["description"]
    props = schema["parameters"]["properties"]

    assert "assembly_mode" in desc
    assert "first_model" in desc
    assert "asymmetric_unit" in desc
    assert "NMR" in desc

    assert props["assembly_mode"]["enum"] == ["complete", "first_model", "asymmetric_unit"]
    assert props["chains"]["type"] == "array"
    assert props["chains"]["items"] == {"type": "string"}
