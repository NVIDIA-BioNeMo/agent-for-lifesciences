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

"""What a state file holds, as tolerant models.

Every model ignores fields it does not know and every field added after 1.0
must have a default: that is what lets a build read any minor version of its
own major (see version.py). Length limits mirror the columns the records are
written back into, so a hand-edited file fails here rather than in the
database.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

MANIFEST_NAME = "manifest.json"
SESSION_NAME = "session.json"
ARTIFACTS_NAME = "artifacts.json"
VIEWER_NAME = "viewer.json"
ARTIFACT_DIR = "artifacts/"


class _Tolerant(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Manifest(_Tolerant):
    format: str
    state_version: str
    app_version: Optional[str] = None
    saved_at: Optional[datetime] = None
    source_session_id: Optional[str] = Field(default=None, max_length=128)
    counts: dict[str, int] = Field(default_factory=dict)


class MessageRecord(_Tolerant):
    role: Literal["user", "assistant", "tool", "system"]
    content: str = ""
    reasoning: Optional[str] = None
    tool_calls: Optional[list[Any]] = None
    tool_call_id: Optional[str] = Field(default=None, max_length=64)
    name: Optional[str] = Field(default=None, max_length=128)
    extra: Optional[dict[str, Any]] = None
    created_at: Optional[datetime] = None


class TurnRecord(_Tolerant):
    seq: int = Field(ge=1)
    created_at: Optional[datetime] = None
    messages: list[MessageRecord] = Field(default_factory=list)


class CompactionRecord(_Tolerant):
    through_turn_seq: int = Field(ge=1)
    content: str = ""
    model_id: Optional[str] = Field(default=None, max_length=64)
    estimated_tokens: int = 0
    created_at: Optional[datetime] = None


class SummaryNodeRecord(_Tolerant):
    id: str = Field(min_length=4, max_length=32)
    kind: str = Field(default="leaf", max_length=16)
    depth: int = Field(default=0, ge=0)
    min_turn_seq: int = Field(ge=1)
    max_turn_seq: int = Field(ge=1)
    child_ids: list[str] = Field(default_factory=list)
    superseded_by_id: Optional[str] = Field(default=None, max_length=32)
    content: str = ""
    token_count: int = Field(default=0, ge=0)
    artifact_refs: list[str] = Field(default_factory=list)
    model_id: Optional[str] = Field(default=None, max_length=64)
    summary_source: str = Field(default="llm", max_length=32)
    created_at: Optional[datetime] = None


class ConversationRecord(_Tolerant):
    id: Optional[str] = None
    model_id: Optional[str] = Field(default=None, max_length=64)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    turns: list[TurnRecord] = Field(default_factory=list)
    # Added in 1.1. A 1.0 file has none, and its turns are simply all in context
    # until a later turn compacts them again.
    compactions: list[CompactionRecord] = Field(default_factory=list)
    # Added in 1.2. Append-only LCM Summary DAG nodes (active roots + superseded children).
    summary_nodes: list[SummaryNodeRecord] = Field(default_factory=list)


class FindingRecord(_Tolerant):
    conversation_id: Optional[str] = None
    turn_seq: int = 1
    iteration: int = 0
    tool_name: str = Field(max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    input_refs: list[str] = Field(default_factory=list)
    output_refs: list[str] = Field(default_factory=list)
    scalars: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    success: bool = True
    created_at: Optional[datetime] = None


class CandidateRecord(_Tolerant):
    smiles: str
    origin: str = Field(default="", max_length=128)
    properties: dict[str, Any] = Field(default_factory=dict)
    scores: dict[str, Any] = Field(default_factory=dict)
    gates: list[dict[str, Any]] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    passed: Optional[bool] = None
    notes: str = ""
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class JobRecord(_Tolerant):
    id: str
    tool_name: str = Field(max_length=255)
    status: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    job_type: Optional[str] = Field(default=None, max_length=32)
    progress: Optional[dict[str, Any]] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    depends_on_job_id: Optional[str] = None


class SessionDocument(_Tolerant):
    conversations: list[ConversationRecord] = Field(default_factory=list)
    findings: list[FindingRecord] = Field(default_factory=list)
    candidates: list[CandidateRecord] = Field(default_factory=list)
    jobs: list[JobRecord] = Field(default_factory=list)
    # SelectionInfo.to_dict() entries; SelectionInfo.from_dict is already tolerant.
    selections: list[dict[str, Any]] = Field(default_factory=list)


class ArtifactRecord(_Tolerant):
    reference: str = Field(min_length=3, max_length=64)
    data_type: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    description: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[datetime] = None
    size_bytes: Optional[int] = Field(default=None, ge=0)
    path: str
