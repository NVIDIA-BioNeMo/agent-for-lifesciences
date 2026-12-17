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
"""Add conversation compactions

Revision ID: 0014
Revises: 0013
Create Date: 2026-11-13

A compaction is a model-written summary that stands in for a conversation's
earliest turns once they no longer fit the context window. The transcript
itself is untouched; only the newest compaction per conversation is read.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from api.alembic.helpers import index_exists, table_exists

revision: str = "0014"
down_revision: Union[str, None] = "0013"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if not table_exists("conversation_compactions"):
        op.create_table(
            "conversation_compactions",
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("conversation_id", sa.Uuid(), nullable=False),
            sa.Column("through_turn_seq", sa.Integer(), nullable=False),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("model_id", sa.String(64), nullable=True),
            sa.Column("estimated_tokens", sa.Integer(), nullable=False, server_default="0"),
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
        "conversation_compactions", "ix_conversation_compactions_conversation_id"
    ):
        op.create_index(
            "ix_conversation_compactions_conversation_id",
            "conversation_compactions",
            ["conversation_id"],
        )


def downgrade() -> None:
    op.drop_index(
        "ix_conversation_compactions_conversation_id",
        table_name="conversation_compactions",
    )
    op.drop_table("conversation_compactions")
