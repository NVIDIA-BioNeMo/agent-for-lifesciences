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

"""Context assembly and budgeting.

The conversation record and the model's context are different things: the
record is everything that happened, the context is a view of it rendered to
fit a token budget. This package owns the second half of that.

``budget`` measures what a prompt costs. ``assembler`` decides what to leave
out when that cost exceeds the model's window, degrading older content through
four levels rather than dropping it. ``compaction`` replaces the oldest turns
with a model-written summary once they no longer fit. ``rehydrate`` turns
stored records back into messages a provider will accept. ``transforms`` and
``responses`` are the training side's half of the ladder.

Exports resolve lazily. The training agent imports ``api.context.responses``
from a venv without LangChain; importing the assembler here eagerly made that
import fail, and the agent's fallback then ran every rollout with no ladder.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "AssemblyReport": "assembler",
    "ContextAssembler": "assembler",
    "build_context_assembler": "assembler",
    "record_assembly_on_span": "assembler",
    "split_into_turns": "assembler",
    "CONTEXT_SAFETY_MARGIN_TOKENS": "budget",
    "BudgetReport": "budget",
    "check_context_budget": "budget",
    "estimate_messages_tokens": "budget",
    "estimate_tokens": "budget",
    "record_budget_on_span": "budget",
    "record_estimate_error": "budget",
    "rehydrate_messages": "rehydrate",
    "DegradeReport": "responses",
    "degrade_responses_input": "responses",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value
