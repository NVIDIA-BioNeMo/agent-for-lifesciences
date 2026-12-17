# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and live-binary integration tests for services/gnina."""

from __future__ import annotations

import subprocess
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.scoring import (
    GninaRuntimeInfo,
    _invoke_gnina,
    detect_gnina,
    parse_gnina_output_sdf,
    split_sdf_records,
)

# Minimal valid pocket PDB (small peptide helix fragment around (10, 10, 10))
MINI_RECEPTOR_PDB = """\
ATOM      1  N   ALA A   1       6.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       6.500  11.350  10.000  1.00 20.00           C
ATOM      3  C   ALA A   1       8.000  11.450  10.000  1.00 20.00           C
ATOM      4  O   ALA A   1       8.650  10.400  10.000  1.00 20.00           O
ATOM      5  CB  ALA A   1       5.950  12.100  11.200  1.00 20.00           C
ATOM      6  N   LEU A   2      14.000  10.000  10.000  1.00 20.00           N
ATOM      7  CA  LEU A   2      14.500   8.650  10.000  1.00 20.00           C
ATOM      8  C   LEU A   2      16.000   8.550  10.000  1.00 20.00           C
ATOM      9  O   LEU A   2      16.650   9.600  10.000  1.00 20.00           O
ATOM     10  CB  LEU A   2      13.950   7.900  11.200  1.00 20.00           C
END
"""

# Minimal 3D benzene pose positioned near (10.0, 10.0, 10.0)
MINI_LIGAND_SDF = """\
benzene_pose_0
  RDKit          3D

  6  6  0  0  0  0  0  0  0  0999 V2000
   10.0000   11.3900   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   11.2040   10.6950   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   11.2040    9.3050   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   10.0000    8.6100   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    8.7960    9.3050   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    8.7960   10.6950   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0
  2  3  1  0
  3  4  2  0
  4  5  1  0
  5  6  2  0
  6  1  1  0
M  END
> <compound_id>
CMPD_001

> <canonical_smiles>
c1ccccc1

> <vina_affinity>
-5.40

$$$$
"""

FAKE_GNINA_OUTPUT_SDF = """\
benzene_pose_0
  OpenBabel01012600003D

  6  6  0  0  0  0  0  0  0  0999 V2000
   10.0100   11.3900   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   11.2140   10.6950   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   11.2140    9.3050   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   10.0100    8.6100   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    8.8060    9.3050   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    8.8060   10.6950   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0
  2  3  1  0
  3  4  2  0
  4  5  1  0
  5  6  2  0
  6  1  1  0
M  END
> <minimizedAffinity>
-5.32000

> <CNNscore>
0.81250

> <CNNaffinity>
6.40000

> <CNNvariance>
0.18400

$$$$
"""


def test_parse_gnina_output_sdf_extracts_scores_and_preserves_metadata():
    in_records = split_sdf_records(MINI_LIGAND_SDF)
    poses, enriched = parse_gnina_output_sdf(
        FAKE_GNINA_OUTPUT_SDF,
        input_records=in_records,
        preserve_input_metadata=True,
    )
    assert len(poses) == 1
    p = poses[0]
    assert p.name == "benzene_pose_0"
    assert p.compound_id == "CMPD_001"
    assert p.cnn_score == pytest.approx(0.8125)
    assert p.cnn_affinity == pytest.approx(6.4)
    # CNN_VS auto-computed as CNNscore * CNNaffinity when absent
    assert p.cnn_vs == pytest.approx(0.8125 * 6.4, rel=1e-4)
    assert p.cnn_variance == pytest.approx(0.184)
    assert p.minimized_affinity == pytest.approx(-5.32)
    assert p.vina_affinity == pytest.approx(-5.40)
    assert p.rmsd_from_input == pytest.approx(0.01, abs=1e-3)
    assert "<compound_id>\nCMPD_001" in enriched
    assert "<canonical_smiles>\nc1ccccc1" in enriched
    assert "<CNN_VS>" in enriched


def test_parse_gnina_output_sdf_avoids_metadata_drift_when_record_dropped():
    """If GNINA drops input record 0, output record 1 must keep record 1's metadata."""
    rec0 = MINI_LIGAND_SDF.replace("benzene_pose_0", "pose_A").replace("CMPD_001", "CMPD_A").replace("-5.40", "-8.10")
    rec1 = MINI_LIGAND_SDF.replace("benzene_pose_0", "pose_B").replace("CMPD_001", "CMPD_B").replace("-5.40", "-6.20")
    in_records = split_sdf_records(rec0 + "\n" + rec1)
    assert len(in_records) == 2

    # Output contains ONLY record 1 (tagged with _aevom_pose_idx=1)
    out_only_1 = FAKE_GNINA_OUTPUT_SDF.replace("benzene_pose_0", "pose_B").replace(
        "$$$$", "> <_aevom_pose_idx>\n1\n\n$$$$"
    )
    poses, enriched = parse_gnina_output_sdf(
        out_only_1,
        input_records=in_records,
        preserve_input_metadata=True,
    )
    assert len(poses) == 1
    assert poses[0].pose_index == 1
    assert poses[0].compound_id == "CMPD_B"
    assert poses[0].vina_affinity == pytest.approx(-6.20)
    assert "_aevom_pose_idx" not in enriched


def test_pose_rmsd_invariant_to_openbabel_atom_reordering():
    """Unmoved pose whose heavy atoms were permuted by OpenBabel must have RMSD 0.0."""
    # Reverse the 6 ring atoms of benzene while preserving identical 3D coordinates + bonds
    reordered_output = """\
benzene_pose_0
  OpenBabel01012600003D

  6  6  0  0  0  0  0  0  0  0999 V2000
    8.7960   10.6950   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    8.7960    9.3050   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   10.0000    8.6100   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   11.2040    9.3050   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   11.2040   10.6950   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   10.0000   11.3900   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0
  2  3  1  0
  3  4  2  0
  4  5  1  0
  5  6  2  0
  6  1  1  0
M  END
> <minimizedAffinity>
-5.40000

> <CNNscore>
0.80000

> <CNNaffinity>
6.00000

$$$$
"""
    in_records = split_sdf_records(MINI_LIGAND_SDF)
    poses, _ = parse_gnina_output_sdf(
        reordered_output,
        input_records=in_records,
        preserve_input_metadata=True,
    )
    assert len(poses) == 1
    assert poses[0].rmsd_from_input == pytest.approx(0.0, abs=1e-4)


def test_gpu_to_cpu_auto_fallback_on_cuda_error():
    fake_info = GninaRuntimeInfo(
        available=True,
        version="gnina 1.3.2",
        binary="/usr/local/bin/gnina",
        gpu_available=True,
        gpu_name="L40S",
        device_default="gpu",
    )
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if "--no_gpu" not in cmd:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="CUDA error: no kernel image is available"
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    with patch("app.scoring.subprocess.run", side_effect=fake_run):
        proc, gpu_used, warnings = _invoke_gnina(
            ["--score_only"], requested_device="auto", info=fake_info
        )

    assert proc.returncode == 0
    assert gpu_used is False
    assert len(calls) == 2
    assert "--no_gpu" not in calls[0]
    assert "--no_gpu" in calls[1]
    assert any("falling back to CPU" in w for w in warnings)


def test_health_and_info_endpoints():
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert "gnina_available" in body
    assert "gpu_available" in body

    r_info = client.get("/info")
    assert r_info.status_code == 200
    info_body = r_info.json()
    assert info_body["service"] == "gnina"
    assert "default" in info_body["supported_cnn_models"]


def test_live_gnina_rescore_and_minimize():
    """Live test against the real GNINA binary inside the built container."""
    rt = detect_gnina()
    if not rt.available:
        pytest.skip("GNINA binary not installed in this environment")

    client = TestClient(app)

    # 1. Score-only rescore with default ensemble (must omit --cnn on GNINA 1.3+)
    r1 = client.post(
        "/rescore",
        json={
            "receptor_pdb": MINI_RECEPTOR_PDB,
            "ligands_sdf": MINI_LIGAND_SDF,
            "cnn_model": "default",
            "minimize": False,
            "seed": 42,
            "device": "auto",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["success"] is True, d1.get("error")
    assert len(d1["poses"]) == 1
    pose = d1["poses"][0]
    assert pose["compound_id"] == "CMPD_001"
    assert 0.0 <= pose["cnn_score"] <= 1.0
    assert pose["cnn_affinity"] is not None
    assert pose["cnn_vs"] is not None
    assert pose["cnn_variance"] is not None
    assert pose["minimized_affinity"] is not None

    # 2. Local minimization + CNN rescore
    r2 = client.post(
        "/rescore",
        json={
            "receptor_pdb": MINI_RECEPTOR_PDB,
            "ligands_sdf": MINI_LIGAND_SDF,
            "cnn_model": "fast",
            "minimize": True,
            "seed": 42,
            "device": "auto",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["success"] is True, d2.get("error")
    assert d2["minimized"] is True
    assert len(d2["poses"]) == 1
    assert d2["poses"][0]["cnn_score"] is not None
    assert d2["poses"][0]["rmsd_from_input"] is not None
