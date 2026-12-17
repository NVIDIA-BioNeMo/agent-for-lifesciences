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

"""Assembled AevomClient and singleton factory functions."""

from typing import Optional

from .chem_mixin import ClientChemMixin
from .criteria import _load_sascorer, check_criteria
from .errors import (
    _STANDARD_HEAVY_ATOMS,
    _THREE_TO_ONE,
    AccessDeniedError,
    AevomError,
    LigandNotPreparedError,
    ReferenceNotFoundError,
    Selection,
    StorageError,
    VisualizationError,
)
from .external_mixin import ClientExternalMixin
from .io_mixin import DOWNLOAD_BLOCK_BYTES, ClientIOMixin
from .smiles_diag import (
    FUNCTIONAL_GROUPS,
    UNSTABLE_GROUPS,
    _looks_like_reference,
    _multi_record_error,
    _sdf_record_count,
    describe_molecule,
    diagnose_smiles,
    unstable_group,
)
from .trajectories_mixin import (
    TRAJECTORY_MEMORY_LIMIT_BYTES,
    TRAJECTORY_UNSELECTED_WARN_ATOMS,
    TRAJECTORY_UNSELECTED_WARN_COORDS,
    ClientTrajectoriesMixin,
    _check_trajectory_memory,
    _frame_count,
    _trajectory_format,
    _warn_unselected_solvent_trajectory,
)
from .vision_mixin import ClientVisionMixin


class AevomClient(
    ClientIOMixin,
    ClientChemMixin,
    ClientVisionMixin,
    ClientTrajectoriesMixin,
    ClientExternalMixin,
):
    """Client for loading and storing molecular data in Aevom's sandbox environment.

    Pre-loaded as ``aevom`` in sandbox globals; ``help(aevom.<name>)`` documents
    any helper and ``aevom.allowed_refs`` lists accessible references.

    1. LOADING DATA
       - load(), load_json(), load_pdb(), load_sdf(), load_smiles(), load_safe(),
         load_text(), load_table(), load_df(), load_sequence(), load_selection(),
         load_coords(), load_array(), load_rdkit_mol(), load_sdf_records(),
         load_pdb_structure() / load_structure(), load_sdf_structure(),
         chain_sequences(), reference_smiles(), three_to_one(), clear_cache()

    2. STORING DATA
       - store(), store_json(), store_csv(), store_smiles(), store_sdf(),
         store_pdb(), store_safe(), store_array(), store_selection()

    3. VISUALIZATION
       - visualize(), visualize_pdb(), show_figure()

    4. RDKIT & LEAD OPTIMISATION HELPERS
       - mol_from_smiles(), mol_from_sdf(), mol_to_sdf(), sanitize_mol(),
         embed_mol_3d(), canonical_smiles()
       - describe_molecule(), diagnose_smiles(), unstable_group(), check_criteria()
       - sa_score(), enumerate_analogs()
       - safe_from_smiles(), smiles_from_safe(), scaffold_to_safe()
       - remember_candidates(), recall_candidates()

    5. PROGRAMMATIC 3D VISION, POCKETS, AND POSES
       - inspect_pose(), pocket_profile(), corridor_residues(), pose_drift()
       - probe_grid(), constrained_pose(), ligand_from_pdb()

    6. DATABASE LOOKUPS (proxied via backend)
       - lookup_ccd_code(), search_pubchem(), get_pubchem_properties(),
         download_pubchem_sdf()

    7. MD TRAJECTORIES
       - load_topology(), load_trajectory(), iter_trajectory()
    """

    describe_molecule = staticmethod(describe_molecule)
    diagnose_smiles = staticmethod(diagnose_smiles)
    unstable_group = staticmethod(unstable_group)
    check_criteria = staticmethod(check_criteria)
    UNSTABLE_GROUPS = UNSTABLE_GROUPS
    LigandNotPreparedError = LigandNotPreparedError

    def __init__(
        self,
        session_token: str,
        backend_url: str,
        allowed_refs: Optional[set[str]] = None,
    ):
        self._session_token = session_token
        self._backend_url = backend_url.rstrip("/")
        self._allowed_refs = allowed_refs or set()
        self._cache: dict[str, bytes] = {}


_client: Optional[AevomClient] = None


def get_client() -> Optional[AevomClient]:
    """Get the global Aevom client instance."""
    return _client


def set_client(client: AevomClient) -> None:
    """Set the global Aevom client instance."""
    global _client
    _client = client


def create_client(
    session_token: str,
    backend_url: str,
    allowed_refs: Optional[set[str]] = None,
) -> AevomClient:
    """Create and set the global Aevom client."""
    client = AevomClient(session_token, backend_url, allowed_refs)
    set_client(client)
    return client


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
