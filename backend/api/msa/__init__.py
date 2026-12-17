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

"""Multiple sequence alignments, shared by msa_search and the folding tools."""

from .backends import Alignment, ColabFoldBackend, MsaError, NimBackend
from .resolve import (
    MSA_MODES,
    ChainMsa,
    chain_msa_ref_property,
    default_msa_mode,
    msa_metadata,
    msa_mode_property,
    msa_summary_lines,
    parse_msa_mode,
    resolve_chain_msa,
    top_level_msa_ref_property,
)
from .service import (
    MsaResult,
    clear_memory_cache,
    get_msa,
    msa_backend_name,
    seed_msa_cache,
    sequence_from_text,
)

__all__ = [
    "MSA_MODES",
    "Alignment",
    "ChainMsa",
    "ColabFoldBackend",
    "MsaError",
    "MsaResult",
    "NimBackend",
    "chain_msa_ref_property",
    "clear_memory_cache",
    "default_msa_mode",
    "get_msa",
    "msa_backend_name",
    "msa_metadata",
    "msa_mode_property",
    "msa_summary_lines",
    "parse_msa_mode",
    "resolve_chain_msa",
    "seed_msa_cache",
    "sequence_from_text",
    "top_level_msa_ref_property",
]
