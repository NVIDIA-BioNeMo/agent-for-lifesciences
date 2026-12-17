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

"""Public facade for the sandbox ``aevom`` client.

Implementation lives in ``services/pyexec/app/client/``:
- ``errors.py``: Exceptions, residue tables, and ``Selection``
- ``smiles_diag.py``: SMILES/SDF diagnostics and functional-group description
- ``criteria.py``: Multi-parameter lead-optimisation criteria and SA scorer
- ``io_mixin.py``: Backend artifact load/store HTTP transport and visualization
- ``chem_mixin.py``: RDKit helpers (including ``sanitize_mol``), analogs, SAFE, poses
- ``trajectories_mixin.py``: MDTraj topology/trajectory loaders and memory guards
- ``external_mixin.py``: Backend-proxied PubChem and RCSB CCD lookups

Example workflow inside ``python_execute``:

    hit = aevom.search_pubchem("aspirin")
    smiles_ref = aevom.store_smiles(hit["isomeric_smiles"], description="Aspirin")
    mol = aevom.mol_from_smiles(hit["isomeric_smiles"])
    aevom.embed_mol_3d(mol)
    aevom.visualize(mol, label="Aspirin")
"""

from .client import (
    DOWNLOAD_BLOCK_BYTES,
    FUNCTIONAL_GROUPS,
    TRAJECTORY_MEMORY_LIMIT_BYTES,
    TRAJECTORY_UNSELECTED_WARN_ATOMS,
    TRAJECTORY_UNSELECTED_WARN_COORDS,
    UNSTABLE_GROUPS,
    _STANDARD_HEAVY_ATOMS,
    _THREE_TO_ONE,
    AccessDeniedError,
    AevomClient,
    AevomError,
    LigandNotPreparedError,
    ReferenceNotFoundError,
    Selection,
    StorageError,
    VisualizationError,
    _check_trajectory_memory,
    _frame_count,
    _load_sascorer,
    _looks_like_reference,
    _multi_record_error,
    _sdf_record_count,
    _trajectory_format,
    _warn_unselected_solvent_trajectory,
    check_criteria,
    create_client,
    describe_molecule,
    diagnose_smiles,
    get_client,
    set_client,
    unstable_group,
)

__all__ = [
    "AevomClient",
    "AevomError",
    "ReferenceNotFoundError",
    "AccessDeniedError",
    "VisualizationError",
    "StorageError",
    "LigandNotPreparedError",
    "Selection",
    "_STANDARD_HEAVY_ATOMS",
    "_THREE_TO_ONE",
    "UNSTABLE_GROUPS",
    "FUNCTIONAL_GROUPS",
    "unstable_group",
    "describe_molecule",
    "diagnose_smiles",
    "_looks_like_reference",
    "_sdf_record_count",
    "_multi_record_error",
    "check_criteria",
    "_load_sascorer",
    "DOWNLOAD_BLOCK_BYTES",
    "TRAJECTORY_MEMORY_LIMIT_BYTES",
    "TRAJECTORY_UNSELECTED_WARN_ATOMS",
    "TRAJECTORY_UNSELECTED_WARN_COORDS",
    "_trajectory_format",
    "_frame_count",
    "_check_trajectory_memory",
    "_warn_unselected_solvent_trajectory",
    "get_client",
    "set_client",
    "create_client",
]
