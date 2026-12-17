# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use a local OpenFold3 NIM for the built-in prediction tool.

Verified against NIM 1.6.0 on ARM64: model id ``openfold3``.
"""
from .base import NIMAdapter

ADAPTER = NIMAdapter(
    key="openfold3",
    label="OpenFold3",
    model_ids=("openfold/openfold3", "openfold3"),
    serves_builtin_tools=(("openfold3", "/biology/openfold/openfold3/predict"),),
    summary="Structure prediction. Replaces the hosted OpenFold3 endpoint for this session.",
)
