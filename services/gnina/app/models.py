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

"""Pydantic schemas for the GNINA CNN rescoring & docking microservice."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

SUPPORTED_CNN_MODELS: tuple[str, ...] = (
    "default",
    "crossdock_default2018",
    "dense",
    "fast",
)


class HealthResponse(BaseModel):
    status: str
    gnina_available: bool
    gnina_version: str = ""
    gpu_available: bool = False
    device_default: str = "cpu"


class InfoResponse(BaseModel):
    service: str = "gnina"
    gnina_available: bool
    gnina_version: str = ""
    gnina_binary: str = ""
    gpu_available: bool = False
    gpu_name: Optional[str] = None
    device_default: str = "cpu"
    supported_cnn_models: list[str] = Field(
        default_factory=lambda: list(SUPPORTED_CNN_MODELS)
    )
    max_concurrent_jobs: int = 1


class PoseScore(BaseModel):
    pose_index: int
    name: str = ""
    compound_id: Optional[str] = None
    cnn_score: Optional[float] = None
    cnn_affinity: Optional[float] = None
    cnn_vs: Optional[float] = None
    cnn_variance: Optional[float] = None
    minimized_affinity: Optional[float] = None
    vina_affinity: Optional[float] = None
    rmsd_from_input: Optional[float] = None


class RescoreRequest(BaseModel):
    receptor_pdb: str = Field(..., min_length=10, description="Receptor structure in PDB or PDBQT format.")
    receptor_format: Literal["pdb", "pdbqt"] = "pdb"
    ligands_sdf: str = Field(..., min_length=10, description="Single- or multi-record SDF containing 3D ligand poses.")
    cnn_model: Literal["default", "crossdock_default2018", "dense", "fast"] = "default"
    minimize: bool = Field(
        default=False,
        description="If True, run local gradient minimization (--minimize) before CNN scoring; otherwise --score_only.",
    )
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    device: Literal["auto", "gpu", "cpu"] = "auto"
    cpu_threads: int = Field(default=4, ge=1, le=64)


class RescoreResponse(BaseModel):
    success: bool
    poses: list[PoseScore] = Field(default_factory=list)
    rescored_sdf: str = ""
    cnn_model: str = "default"
    minimized: bool = False
    gpu_accelerated: bool = False
    runtime_seconds: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class DockRequest(BaseModel):
    receptor_pdb: str = Field(..., min_length=10)
    receptor_format: Literal["pdb", "pdbqt"] = "pdb"
    ligand_sdf: str = Field(..., min_length=10)
    center_x: Optional[float] = None
    center_y: Optional[float] = None
    center_z: Optional[float] = None
    size_x: float = Field(default=20.0, gt=2.0, le=80.0)
    size_y: float = Field(default=20.0, gt=2.0, le=80.0)
    size_z: float = Field(default=20.0, gt=2.0, le=80.0)
    autobox_ligand_sdf: Optional[str] = None
    autobox_add: float = Field(default=4.0, ge=0.0, le=20.0)
    cnn_model: Literal["default", "crossdock_default2018", "dense", "fast"] = "default"
    cnn_scoring: Literal["rescore", "refinement", "all", "none"] = "rescore"
    exhaustiveness: int = Field(default=8, ge=1, le=64)
    num_modes: int = Field(default=9, ge=1, le=50)
    flex_residues: Optional[list[str]] = Field(
        default=None,
        description="Optional flexible sidechains in GNINA chain:resnum syntax (e.g., ['A:257', 'A:339']).",
    )
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    device: Literal["auto", "gpu", "cpu"] = "auto"
    cpu_threads: int = Field(default=4, ge=1, le=64)


class DockResponse(BaseModel):
    success: bool
    poses: list[PoseScore] = Field(default_factory=list)
    docked_sdf: str = ""
    cnn_model: str = "default"
    cnn_scoring: str = "rescore"
    gpu_accelerated: bool = False
    runtime_seconds: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None
