# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Route protein MSA searches to a registered local MSA Search NIM."""
from .base import NIMAdapter

ADAPTER = NIMAdapter(
    key="msa-search",
    label="MSA Search",
    model_ids=("colabfold/msa-search", "msa-search"),
    serves_builtin_tools=(("msa_search", "/biology/colabfold/msa-search/predict"),),
    summary="Protein sequence alignment. Replaces the hosted MSA Search endpoint for this session.",
)
