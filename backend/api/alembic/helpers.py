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

"""Idempotency and dialect helpers for Alembic migrations.

Production databases created before Alembic was wired into ``ensure_schema()``
have no ``alembic_version`` row while carrying a mix of tables created at
different revisions (for example, ephemeral tables recreated by ``create_all``
at the latest schema alongside a durable ``training_queries`` table created at
revision ``0002``). Guarding DDL steps through SQLAlchemy's inspector lets
``alembic upgrade head`` bring fresh, partially-migrated, and reset databases
to ``head`` cleanly without failing on objects that already exist.
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


def jsonb_type() -> sa.types.TypeEngine:
    """JSONB on PostgreSQL, plain JSON on SQLite for fast native unit tests."""
    return sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def table_exists(table_name: str) -> bool:
    """Return True if ``table_name`` exists on the active migration bind."""
    return sa.inspect(op.get_bind()).has_table(table_name)


def column_exists(table_name: str, column_name: str) -> bool:
    """Return True if ``column_name`` exists on ``table_name``."""
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(table_name):
        return False
    return any(col["name"] == column_name for col in inspector.get_columns(table_name))


def column_nullable(table_name: str, column_name: str) -> bool | None:
    """Return whether ``column_name`` is nullable, or None if absent."""
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(table_name):
        return None
    for col in inspector.get_columns(table_name):
        if col["name"] == column_name:
            return bool(col.get("nullable", True))
    return None


def index_exists(table_name: str, index_name: str) -> bool:
    """Return True if ``index_name`` exists on ``table_name``."""
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(table_name):
        return False
    return any(idx["name"] == index_name for idx in inspector.get_indexes(table_name))


def ensure_pg_enum_value(type_name: str, label: str) -> None:
    """Add ``label`` to PostgreSQL enum ``type_name`` when the type exists and lacks it.

    PostgreSQL 12+ supports ``ALTER TYPE ... ADD VALUE IF NOT EXISTS`` inside a
    normal transaction as long as the new label is not inserted into a table row
    in that same transaction, so this avoids ``autocommit_block()`` (which would
    prematurely commit an outer ``ensure_schema()`` advisory-locked transaction).
    """
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    type_present = bind.execute(
        sa.text("SELECT 1 FROM pg_type WHERE typname = :type_name"),
        {"type_name": type_name},
    ).scalar()
    if not type_present:
        return

    label_present = bind.execute(
        sa.text(
            "SELECT 1 FROM pg_type t "
            "JOIN pg_enum e ON t.oid = e.enumtypid "
            "WHERE t.typname = :type_name AND e.enumlabel = :label"
        ),
        {"type_name": type_name, "label": label},
    ).scalar()
    if not label_present:
        # Identifier and literal are fixed constants from migration files.
        safe_type = type_name.replace('"', '""')
        safe_label = label.replace("'", "''")
        op.execute(sa.text(f'ALTER TYPE "{safe_type}" ADD VALUE IF NOT EXISTS \'{safe_label}\''))
