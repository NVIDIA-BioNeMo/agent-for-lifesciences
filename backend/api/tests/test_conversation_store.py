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

"""What the conversation store hands back to the context assembler."""

from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from api.conversations import ConversationStore
from api.db.models import Base, Finding

pytest.importorskip("aiosqlite", reason="async SQLite driver for the DB-free suite")

SESSION = "33333333-3333-4333-8333-333333333333"


@compiles(JSONB, "sqlite")
def _jsonb_as_json(element, compiler, **kw):  # pragma: no cover - trivial
    return "JSON"


@compiles(UUID, "sqlite")
def _uuid_as_char(element, compiler, **kw):  # pragma: no cover - trivial
    return "CHAR(36)"


@pytest_asyncio.fixture
async def factory():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


async def _conversation_with_turns(factory, turns: int):
    async with factory() as db:
        store = ConversationStore(db)
        conversation = await store.get_or_create_conversation(SESSION, "model-a")
        for index in range(1, turns + 1):
            turn = await store.start_turn(conversation.id)
            await store.append_message(turn.id, role="user", content=f"question {index}")
            await store.append_message(turn.id, role="assistant", content=f"answer {index}")
        await db.commit()
        return conversation.id


@pytest.mark.asyncio
async def test_without_a_compaction_the_context_transcript_is_the_whole_record(factory):
    await _conversation_with_turns(factory, 3)
    async with factory() as db:
        compaction, messages = await ConversationStore(db).get_context_transcript(SESSION)

    assert compaction is None
    assert [m["content"] for m in messages if m["role"] == "user"] == [
        "question 1", "question 2", "question 3"
    ]
    assert messages[0]["turn_seq"] == 1


@pytest.mark.asyncio
async def test_the_context_transcript_skips_the_turns_the_newest_compaction_covers(factory):
    conversation_id = await _conversation_with_turns(factory, 5)
    async with factory() as db:
        store = ConversationStore(db)
        await store.record_compaction(conversation_id, through_turn_seq=2, content="SUMMARY 1-2")
        await store.record_compaction(conversation_id, through_turn_seq=3, content="SUMMARY 1-3")
        await db.commit()

    async with factory() as db:
        store = ConversationStore(db)
        compaction, messages = await store.get_context_transcript(SESSION)
        full = await store.get_transcript(SESSION)

    assert compaction["content"] == "SUMMARY 1-3"
    assert {m["turn_seq"] for m in messages} == {4, 5}
    assert len(full) == 10, "the record itself keeps every message"


@pytest.mark.asyncio
async def test_findings_past_the_limit_keep_the_newest_not_the_oldest(factory):
    """The session log must keep showing new results in a long session."""
    started = datetime(2026, 11, 1, tzinfo=timezone.utc)
    async with factory() as db:
        for index in range(250):
            db.add(
                Finding(
                    session_id=SESSION,
                    turn_seq=1 + index // 50,
                    iteration=index % 50,
                    tool_name="vina_dock",
                    arguments={},
                    input_refs=[],
                    output_refs=[],
                    scalars={},
                    summary=f"finding {index}",
                    success=True,
                    created_at=started + timedelta(seconds=index),
                )
            )
        await db.commit()

    async with factory() as db:
        findings = await ConversationStore(db).get_findings(SESSION, limit=200)

    assert len(findings) == 200
    assert findings[-1]["summary"] == "finding 249"
    assert findings[0]["summary"] == "finding 50"
