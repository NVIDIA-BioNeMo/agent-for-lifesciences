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
"""Add LCM conversation summary DAG nodes

Revision ID: 0015
Revises: 0014
Create Date: 2026-11-20

Replaces single-blob overwrite compaction reads with an append-only Lossless
Context Management (LCM) Hierarchical Summary DAG (`leaf` depth 0 nodes that
condense into `depth >= 1` parent nodes at fanout >= 4 while keeping raw
messages and earlier leaves immutable and lossless).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from api.alembic.helpers import index_exists, jsonb_type, table_exists

revision: str = "0015"
down_revision: Union[str, None] = "0014"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if not table_exists("conversation_summary_nodes"):
        op.create_table(
            "conversation_summary_nodes",
            sa.Column("id", sa.String(32), nullable=False),
            sa.Column("conversation_id", sa.Uuid(), nullable=False),
            sa.Column("kind", sa.String(16), nullable=False, server_default="leaf"),
            sa.Column("depth", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("min_turn_seq", sa.Integer(), nullable=False),
            sa.Column("max_turn_seq", sa.Integer(), nullable=False),
            sa.Column("child_ids", jsonb_type(), nullable=False, server_default="[]"),
            sa.Column("superseded_by_id", sa.String(32), nullable=True),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("token_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("artifact_refs", jsonb_type(), nullable=False, server_default="[]"),
            sa.Column("model_id", sa.String(64), nullable=True),
            sa.Column("summary_source", sa.String(32), nullable=False, server_default="llm"),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
            sa.ForeignKeyConstraint(
                ["conversation_id"], ["conversations.id"], ondelete="CASCADE"
            ),
            sa.PrimaryKeyConstraint("id"),
        )
    if not index_exists(
        "conversation_summary_nodes",
        "ix_conversation_summary_nodes_conversation_id",
    ):
        op.create_index(
            "ix_conversation_summary_nodes_conversation_id",
            "conversation_summary_nodes",
            ["conversation_id"],
        )
    if not index_exists(
        "conversation_summary_nodes",
        "ix_conversation_summary_nodes_superseded_by_id",
    ):
        op.create_index(
            "ix_conversation_summary_nodes_superseded_by_id",
            "conversation_summary_nodes",
            ["superseded_by_id"],
        )


def downgrade() -> None:
    if index_exists(
        "conversation_summary_nodes",
        "ix_conversation_summary_nodes_superseded_by_id",
    ):
        op.drop_index(
            "ix_conversation_summary_nodes_superseded_by_id",
            table_name="conversation_summary_nodes",
        )
    if index_exists(
        "conversation_summary_nodes",
        "ix_conversation_summary_nodes_conversation_id",
    ):
        op.drop_index(
            "ix_conversation_summary_nodes_conversation_id",
            table_name="conversation_summary_nodes",
        )
    if table_exists("conversation_summary_nodes"):
        op.drop_table("conversation_summary_nodes")
