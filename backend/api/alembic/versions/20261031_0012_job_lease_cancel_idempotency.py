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

"""Background jobs: reconciler lease, idempotency, cancellation, completion notes

Revision ID: 0012
Revises: 0011
Create Date: 2026-10-31

Roadmap Stage 2a. claimed_by/claimed_until let one API replica at a time
reconcile a job; idempotency_key lets a retried identical call join a running
job; notified_at records when the agent was told a job finished; CANCELLED is
a new terminal status. SQLAlchemy stores enum *names*, so the label added is
'CANCELLED' (0009 added a lowercase label, which nothing writes).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from api.alembic.helpers import (
    column_exists,
    ensure_pg_enum_value,
    index_exists,
    table_exists,
)

revision: str = "0012"
down_revision: Union[str, None] = "0011"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    ensure_pg_enum_value("jobstatus", "CANCELLED")
    if not table_exists("jobs"):
        return
    if not column_exists("jobs", "claimed_by"):
        op.add_column("jobs", sa.Column("claimed_by", sa.String(128), nullable=True))
    if not column_exists("jobs", "claimed_until"):
        op.add_column("jobs", sa.Column("claimed_until", sa.DateTime(timezone=True), nullable=True))
    if not column_exists("jobs", "idempotency_key"):
        op.add_column("jobs", sa.Column("idempotency_key", sa.String(64), nullable=True))
    if not column_exists("jobs", "notified_at"):
        op.add_column("jobs", sa.Column("notified_at", sa.DateTime(timezone=True), nullable=True))
    if not index_exists("jobs", "ix_jobs_idempotency_key"):
        op.create_index("ix_jobs_idempotency_key", "jobs", ["idempotency_key"])


def downgrade() -> None:
    op.drop_index("ix_jobs_idempotency_key", table_name="jobs")
    op.drop_column("jobs", "notified_at")
    op.drop_column("jobs", "idempotency_key")
    op.drop_column("jobs", "claimed_until")
    op.drop_column("jobs", "claimed_by")
