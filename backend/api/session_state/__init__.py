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

"""Saving a whole session to a ``.state`` file and loading it into a new one.

Not to be confused with ``api.state``, which formats the state blocks injected
into the system prompt.
"""

from .routes import STATE_FILES_ENABLED, state_config
from .routes import router as session_state_router
from .version import app_version

__all__ = ["STATE_FILES_ENABLED", "app_version", "session_state_router", "state_config"]
