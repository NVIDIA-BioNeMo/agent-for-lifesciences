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

"""Add job_type and progress to jobs, for background jobs

Revision ID: 0010
Revises: 0009
Create Date: 2026-10-30

Roadmap Stage 1 of molecular dynamics: a BackgroundTool (MDeq) returns at once
and a reconciler polls the upstream service. job_type names the kind of job
(the Task strip labels chips with it) and progress holds the latest progress
the service reported. Both are nullable; jobs that run inline leave them null.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from api.alembic.helpers import column_exists, jsonb_type, table_exists

revision: str = "0010"
down_revision: Union[str, None] = "0009"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if not table_exists("jobs"):
        return
    if not column_exists("jobs", "job_type"):
        op.add_column("jobs", sa.Column("job_type", sa.String(32), nullable=True))
    if not column_exists("jobs", "progress"):
        op.add_column("jobs", sa.Column("progress", jsonb_type(), nullable=True))


def downgrade() -> None:
    op.drop_column("jobs", "progress")
    op.drop_column("jobs", "job_type")
