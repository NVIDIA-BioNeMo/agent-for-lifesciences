# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for analytical ESP-Sim and self-hosted local chemical space index in services/rdkit."""

from __future__ import annotations

import sys
from pathlib import Path

from app.chemspace_local import build_local_index, get_local_index
from app.espsim import compute_espsim


def test_espsim_self_similarity_and_bioisostere_ranking():
    # Reference: benzoic acid
    ref = "O=C(O)c1ccccc1"
    cands = [
        {"id": "self", "smiles": "O=C(O)c1ccccc1"},
        {"id": "fluorobenzoic", "smiles": "O=C(O)c1ccc(F)cc1"},
        {"id": "hexane_decoy", "smiles": "CCCCCC"},
    ]
    res = compute_espsim(
        reference=ref,
        candidates=cands,
        charge_method="mmff94",
        metric="carbo",
        align="crippen",
        num_confs=4,
        include_aligned_sdf=True,
    )
    assert res["success"] is True
    by_id = {r["id"]: r for r in res["results"]}
    assert by_id["self"]["shape_sim"] > 0.90
    assert by_id["self"]["esp_sim"] > 0.90
    assert by_id["fluorobenzoic"]["combined_sim"] > by_id["hexane_decoy"]["combined_sim"]
    assert "V2000" in by_id["self"]["aligned_sdf"] or "V3000" in by_id["self"]["aligned_sdf"]
    assert "torch" not in sys.modules


def test_local_chemspace_index_build_and_multimodal_search(tmp_path: Path):
    records = [
        {"id": "ASPIRIN", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "catalog": "ZINC22_Open", "license": "open"},
        {"id": "SALICYLIC", "smiles": "O=C(O)c1ccccc1O", "catalog": "ZINC22_Open", "license": "open"},
        {"id": "IBUPROFEN", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "catalog": "MolPort", "license": "open"},
        {"id": "CAFFEINE", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "catalog": "ChEMBL", "license": "CC-BY-SA"},
        # Must be strictly rejected by Enamine exclusion guard
        {"id": "ENAMINE_BLOCKED", "smiles": "CC(=O)Oc1ccccc1C(=O)N", "catalog": "Enamine REAL Space", "license": "proprietary"},
    ]
    manifest = build_local_index(records, tmp_path, build_3d_usrcat=True)
    assert manifest["num_compounds"] == 4
    assert manifest["skipped_excluded_enamine"] == 1
    assert manifest["num_3d_usrcat"] == 4

    idx = get_local_index(str(tmp_path))
    info = idx.info()
    assert info["available"] is True
    assert info["loaded_engines"]["substruct_library"] is True
    assert info["loaded_engines"]["fpsim2"] is True or info["loaded_engines"]["numpy_2d"] is True
    assert info["loaded_engines"]["usearch_3d"] is True or info["loaded_engines"]["numpy_3d"] is True

    # 1. 2D Tanimoto similarity
    hits_2d = idx.search_2d("CC(=O)Oc1ccccc1C(=O)O", threshold=0.3, top_k=5)
    assert hits_2d[0]["id"] == "ASPIRIN"
    assert hits_2d[0]["similarity_2d"] == 1.0
    assert all(h["id"] != "ENAMINE_BLOCKED" for h in hits_2d)

    # 2. Substructure SMARTS (carboxylic acid)
    hits_sub = idx.search_substructure("C(=O)O", top_k=10)
    sub_ids = {h["id"] for h in hits_sub}
    assert {"ASPIRIN", "SALICYLIC", "IBUPROFEN"}.issubset(sub_ids)
    assert "CAFFEINE" not in sub_ids

    # 3. 3D USRCAT shape + pharmacophore HNSW
    hits_3d = idx.search_3d_usrcat("CC(=O)Oc1ccccc1C(=O)O", top_k=4)
    assert len(hits_3d) == 4
    assert hits_3d[0]["id"] == "ASPIRIN"
    assert hits_3d[0]["usrcat_sim"] > 0.90
    assert "torch" not in sys.modules
    # FPSim2/PyTables temporarily omitted for CVE-2026-134019; 2D search runs on numpy_2d.
    # Remove/replace this assertion when re-enabling FPSim2 with PyTables >=3.12 (ALLOW_PICKLE=False) or >=3.13.
    assert "tables" not in sys.modules


def test_local_chemspace_uses_memmap_and_chunked_scan_and_fails_loudly_on_h5_only(tmp_path: Path):
    import numpy as np
    import pytest
    from app.chemspace_local import LocalChemspaceIndex

    records = [
        {"id": "ASPIRIN", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "catalog": "ZINC22_Open"},
        {"id": "SALICYLIC", "smiles": "O=C(O)c1ccccc1O", "catalog": "ZINC22_Open"},
        {"id": "IBUPROFEN", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "catalog": "MolPort"},
        {"id": "CAFFEINE", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "catalog": "ChEMBL"},
    ]
    build_local_index(records, tmp_path, build_3d_usrcat=True)
    idx = LocalChemspaceIndex(tmp_path)
    # Packed fingerprints and USRCAT matrices must be memory-mapped (never eagerly materialized)
    assert isinstance(idx._fp_mat, np.memmap)
    assert isinstance(idx._usrcat_vecs, np.memmap)
    # Chunk size 1 exercises multi-chunk scan + top-K merge cleanly
    hits = idx.search_2d("CC(=O)Oc1ccccc1C(=O)O", threshold=0.3, top_k=3, chunk_rows=1)
    assert hits[0]["id"] == "ASPIRIN"
    assert hits[0]["similarity_2d"] == 1.0

    # If fingerprints_u64.npy is absent and only fingerprints.h5 exists without FPSim2, fail loudly
    (tmp_path / "fingerprints_u64.npy").unlink()
    (tmp_path / "fingerprints.h5").write_bytes(b"placeholder")
    idx_h5_only = LocalChemspaceIndex(tmp_path)
    with pytest.raises(RuntimeError, match="fingerprints_u64.npy is missing"):
        idx_h5_only.search_2d("CC(=O)Oc1ccccc1C(=O)O", threshold=0.5, top_k=5)
