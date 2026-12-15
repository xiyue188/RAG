"""Run explicitly with pytest -q -s tests/benchmark_direct_chat.py against the isolated db fixture."""
import statistics
import time

import pytest
from sqlalchemy import event

from backend.db.models import User
from backend.services.chat_service import ChatService


@pytest.mark.asyncio
async def test_direct_chat_cost(db):
    class Fixed:
        def answer_smart_stream(self, question, results, *, conversation_context):
            yield 'alpha'
            yield 'beta'

    async def allowed(transaction=None):
        return True

    actor = '0' * 36
    async with db.session_scope() as sql:
        sql.add(User(id=actor, username='test', password_hash='unused'))
    service = ChatService()
    service.llm = Fixed()
    engine = db.get_engine().sync_engine
    statements = []
    samples = []

    def count(conn, cursor, statement, params, context, many):
        statements.append(statement.split()[0])

    event.listen(engine, 'before_cursor_execute', count)
    try:
        for i in range(12):
            statements.clear()
            first = None
            start = time.perf_counter()
            async for frame in service.answer_stream(f's{i}', 'test', False, owner_id=actor, still_authorized=allowed):
                if frame['type'] == 'answer_chunk' and first is None:
                    first = time.perf_counter()
            assert frame['type'] == 'done' and first is not None
            samples.append(((first - start) * 1000, (time.perf_counter() - start) * 1000, len(statements)))
    finally:
        event.remove(engine, 'before_cursor_execute', count)
    print('Median first/total ms and SQL (2 warmups, 10 measured)',
          [round(statistics.median(col), 2) for col in zip(*samples[2:])])
