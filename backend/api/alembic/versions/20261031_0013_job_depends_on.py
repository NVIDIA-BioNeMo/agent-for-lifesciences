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
"""Background jobs: depends_on_job_id

Revision ID: 0013
Revises: 0012
Create Date: 2026-10-31

Roadmap Stage 4. A background job may wait (PENDING) for another to complete,
e.g. an MDsm production run submitted while its MDeq is still running.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from api.alembic.helpers import column_exists, table_exists

revision: str = "0013"
down_revision: Union[str, None] = "0012"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if table_exists("jobs") and not column_exists("jobs", "depends_on_job_id"):
        op.add_column("jobs", sa.Column("depends_on_job_id", sa.Uuid(), nullable=True))


def downgrade() -> None:
    op.drop_column("jobs", "depends_on_job_id")
