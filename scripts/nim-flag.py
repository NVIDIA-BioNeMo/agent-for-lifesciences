#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read one opt-in flag from .env without evaluating its contents."""
import re
import sys
from pathlib import Path

name = sys.argv[1]
value = "0"
try:
    for line in Path(".env").read_text().splitlines():
        match = re.fullmatch(r"\s*(?:export\s+)?" + re.escape(name) + r"\s*=\s*(['\"]?)([01])\1\s*(?:#.*)?", line)
        if match:
            value = match.group(2)
except FileNotFoundError:
    pass
print(value)
