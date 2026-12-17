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

"""Large artifacts in a blob store: storage_uri and size_bytes, content nullable

Revision ID: 0011
Revises: 0010
Create Date: 2026-10-31

ADR 0002 (amended): a data_artifacts row may keep its bytes in an
S3-compatible store; storage_uri says where and content is then null.
size_bytes lets listings and per-session quotas avoid reading the bytes.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from api.alembic.helpers import column_exists, column_nullable, table_exists

revision: str = "0011"
down_revision: Union[str, None] = "0010"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if not table_exists("data_artifacts"):
        return
    if column_nullable("data_artifacts", "content") is False:
        if op.get_bind().dialect.name == "sqlite":
            with op.batch_alter_table("data_artifacts") as batch_op:
                batch_op.alter_column(
                    "content", existing_type=sa.LargeBinary(), nullable=True
                )
        else:
            op.alter_column(
                "data_artifacts", "content", existing_type=sa.LargeBinary(), nullable=True
            )
    if not column_exists("data_artifacts", "storage_uri"):
        op.add_column("data_artifacts", sa.Column("storage_uri", sa.String(512), nullable=True))
    if not column_exists("data_artifacts", "size_bytes"):
        op.add_column("data_artifacts", sa.Column("size_bytes", sa.BigInteger(), nullable=True))


def downgrade() -> None:
    op.drop_column("data_artifacts", "size_bytes")
    op.drop_column("data_artifacts", "storage_uri")
    op.alter_column("data_artifacts", "content", existing_type=sa.LargeBinary(), nullable=False)
